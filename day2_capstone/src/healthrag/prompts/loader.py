"""Versioned prompt/template loader. Files are named <name>.vN.md; version + sha256 go into every audit record."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

PROMPT_DIR = Path(__file__).resolve().parent


class PromptError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    sha256: str
    text: str


def load_prompt(name: str) -> Prompt:
    """Load the highest version of <name>.vN.md."""
    cands = sorted(PROMPT_DIR.glob(f"{name}.v*.md"), key=lambda p: int(re.search(r"\.v(\d+)\.md$", p.name).group(1)))
    if not cands:
        raise PromptError(f"prompt missing: {name}")
    p = cands[-1]
    raw = p.read_bytes()
    return Prompt(name, re.search(r"\.(v\d+)\.md$", p.name).group(1), hashlib.sha256(raw).hexdigest(), raw.decode("utf-8"))


def load_templates(name: str) -> dict:
    p = PROMPT_DIR / f"{name}.yaml"
    if not p.is_file():
        raise PromptError(f"template missing: {name}.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def prompt_versions() -> dict[str, str]:
    """name -> 'vN:sha12' for every prompt and template file (recorded in audit + index metadata)."""
    out: dict[str, str] = {}
    for p in sorted(PROMPT_DIR.glob("*.v*.md")):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    for p in sorted(PROMPT_DIR.glob("*.yaml")):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return out
