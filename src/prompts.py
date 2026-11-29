from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = PROJECT_ROOT / "prompts"
SUPPORTED_PROMPT_VERSIONS = ("v1", "v2")


class UnknownPromptVersionError(ValueError):
    pass


def load_prompt(prompt_version: str) -> str:
    if prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        raise UnknownPromptVersionError(
            f"Unknown prompt_version: {prompt_version}. "
            f"Expected one of {', '.join(SUPPORTED_PROMPT_VERSIONS)}."
        )

    prompt_path = PROMPT_DIR / f"system_{prompt_version}.txt"
    return prompt_path.read_text(encoding="utf-8").strip()
