"""
Minimal LLaVA prompt compatibility helpers.

This repo originally depended on the upstream LLaVA codebase for:
- image special tokens
- conversation templates (e.g., 'llava_v1', 'vicuna_v1')

For a cleaner public release, we vendor a tiny, self-contained subset that is
enough to build prompts for HF `LlavaForConditionalGeneration`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


# --- Special tokens (match common LLaVA conventions) ---
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


@dataclass
class Conversation:
    """
    Extremely small conversation template inspired by LLaVA/Vicuna formatting.
    Only features used by this repo are implemented.
    """

    system: str
    roles: Tuple[str, str] = ("USER", "ASSISTANT")
    sep: str = "###"
    sep2: str = "</s>"
    messages: List[Tuple[str, Optional[str]]] = None

    def __post_init__(self) -> None:
        if self.messages is None:
            self.messages = []

    def copy(self) -> "Conversation":
        c = Conversation(
            system=self.system,
            roles=self.roles,
            sep=self.sep,
            sep2=self.sep2,
            messages=list(self.messages),
        )
        return c

    def append_message(self, role: str, message: Optional[str]) -> None:
        self.messages.append((role, message))

    def get_prompt(self) -> str:
        # Format:
        # <system>\n
        # ### USER: <msg>\n
        # ### ASSISTANT: <msg>\n
        out: List[str] = []
        if self.system:
            out.append(self.system.strip())
        for role, msg in self.messages:
            if msg is None:
                msg = ""
            out.append(f"{self.sep} {role}: {msg}".rstrip())
        # The upstream often ends assistant turns with sep2; keep it minimal.
        return "\n".join(out).strip() + "\n"


def _default_system_prompt() -> str:
    return (
        "A chat between a curious human and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the human's questions."
    )


conv_templates: dict[str, Conversation] = {
    # Common LLaVA v1 style
    "llava_v1": Conversation(system=_default_system_prompt(), roles=("USER", "ASSISTANT"), sep="###", sep2="</s>"),
    # Vicuna-style variants (kept compatible with our minimal formatter)
    "vicuna_v1": Conversation(system=_default_system_prompt(), roles=("USER", "ASSISTANT"), sep="###", sep2="</s>"),
}


def get_conv_template(name: str) -> Conversation:
    key = (name or "").strip()
    if key in conv_templates:
        return conv_templates[key].copy()
    # Fallback to llava_v1 for unknown modes to keep runs from crashing
    return conv_templates["llava_v1"].copy()

