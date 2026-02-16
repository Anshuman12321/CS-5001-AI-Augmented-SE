from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .llm import OllamaLLM
from .prompt_manager import PromptManager
from .tools import Tools
from .types import AgentConfig, RunResult
from .utils import extract_first_code_block, parse_file_bundle, strip_code_fences


class Agent:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.repo = Path(cfg.repo).resolve()
        self.tools = Tools(self.repo)
        self.prompt_manager = PromptManager()

        # Default prompt variants
        self.planning_variant = "default"
        self.code_gen_variant = "default"

    def _log(self, message: Any) -> None:
        if self.cfg.verbose:
            print(message)

    def _llm(self) -> OllamaLLM:
        return OllamaLLM(
            model=self.cfg.model,
            host=self.cfg.host,
            temperature=self.cfg.temperature,
        )

    def _call_llm(self, prompt: str) -> str:
        return self._llm().generate(prompt)

    def _multi_step_chain(self) -> Callable[[str], str]:
        try:
            from langchain_core.runnables import RunnableLambda
        except Exception:
            return self._call_llm

        return RunnableLambda(self._call_llm).invoke

    def create_program(self, desc: str, module_path: str) -> RunResult:
        """Create a program or project.

        Steps:
        1) produce a plan
        2) draft code / files
        3) write to disk
        """
        run = self._multi_step_chain()

        # Plan
        p1 = self.prompt_manager.get_prompt(
            "planning",
            self.planning_variant,
            desc=desc,
            module_path=module_path,
        )
        self._log(p1)
        plan = run(p1).strip()
        if not plan:
            return RunResult(False, "Model returned empty plan.")

        # Multi-file project mode
        if self.code_gen_variant == "project":
            # Draft bundle
            p2 = self.prompt_manager.get_prompt(
                "code_generation",
                self.code_gen_variant,
                desc=desc,
                module_path=module_path,
                plan=plan,
            )
            self._log(p2)
            draft_raw = run(p2)
            self._log(draft_raw)

            files = parse_file_bundle(draft_raw)

            # If parsing fails, attempt a repair step.
            if not files:
                repair_prompt = self.prompt_manager.get_prompt(
                    "repair",
                    "default",
                    desc=desc,
                    module_path=module_path,
                    plan=draft_raw,
                )
                self._log(repair_prompt)
                repaired_raw = run(repair_prompt)
                self._log(repaired_raw)
                files = parse_file_bundle(repaired_raw)

            if not files:
                return RunResult(False, "Failed to parse file bundle from model output.")

            for rel_path, content in files.items():
                final_content = (content or "").rstrip() + "\n"
                self.tools.write(rel_path, final_content)

            return RunResult(True, f"Wrote {len(files)} files.")

        # Legacy single-module mode
        p2 = self.prompt_manager.get_prompt(
            "code_generation",
            self.code_gen_variant,
            desc=desc,
            module_path=module_path,
            plan=plan,
        )
        self._log(p2)
        draft_raw = run(p2)
        self._log(draft_raw)

        # First, extract a fenced code block if the model mixed prose and code,
        # then strip any surrounding fences.
        draft_block = extract_first_code_block(draft_raw)
        draft = strip_code_fences(draft_block)

        if not draft.strip():
            return RunResult(False, "Model returned empty module draft.")

        final_code = draft.rstrip() + "\n"
        self.tools.write(module_path, final_code)
        return RunResult(True, f"Wrote module: {module_path}")

    def commit_and_push(self, message: str, push: bool) -> RunResult:
        ok, out = self.tools.git_commit(message)
        if not ok:
            return RunResult(False, out)

        if push:
            ok2, out2 = self.tools.git_push()
            if not ok2:
                return RunResult(False, "Commit succeeded, but push failed:\n" + out2)
            return RunResult(True, "Commit and push succeeded.")

        return RunResult(True, "Commit succeeded.")

    def list_available_prompts(self) -> dict[str, list[str]]:
        """List all available prompt tasks and their variants."""
        tasks = self.prompt_manager.list_available_tasks()
        result = {}
        for task in tasks:
            result[task] = self.prompt_manager.list_variants(task)
        return result
