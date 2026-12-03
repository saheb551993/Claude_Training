"""Shared rules engine: one source of truth for hooks, pre-commit, Code-Review Agent and Tab 3.

Rules live in .claude/skills/<skill>/rules/*.yaml. Findings NEVER echo matched content
(secrets / PHI), only rule id, path and line.
"""
from __future__ import annotations

import ast
import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache", "node_modules", "index"}
TEXT_SUFFIXES = {
    ".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".toml", ".sh", ".cfg",
    ".ini", ".html", ".csv", "",
}
MAX_BYTES = 2_000_000


@dataclass(frozen=True)
class Rule:
    id: str
    severity: str
    kind: str
    description: str
    skill: str = ""
    pattern: str = ""
    check: str = ""
    scope: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    allow_synthetic: bool = False
    fix: str = ""
    phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    path: str
    line: int
    message: str
    fix: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class RuleSet:
    rules: list[Rule] = field(default_factory=list)
    allow_synthetic_paths: tuple[str, ...] = ("data/corpus/synthetic/*", "tests/fixtures/*")
    synthetic_marker: str = "SYNTHETIC"

    def by_kind(self, kind: str) -> list[Rule]:
        return [r for r in self.rules if r.kind == kind]

    def get(self, rule_id: str) -> Rule | None:
        return next((r for r in self.rules if r.id == rule_id), None)


def project_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "CLAUDE.md").exists() and (parent / ".claude").is_dir():
            return parent
    return Path.cwd()


def load_rules(root: Path | None = None) -> RuleSet:
    root = root or project_root()
    rs = RuleSet()
    skills = root / ".claude" / "skills"
    if not skills.is_dir():
        return rs
    for rules_file in sorted(skills.glob("*/rules/*.yaml")):
        skill = rules_file.parent.parent.name
        data = yaml.safe_load(rules_file.read_text(encoding="utf-8")) or []
        for item in data:
            if item.get("kind") == "config":
                rs.allow_synthetic_paths = tuple(item.get("allow_synthetic_paths", rs.allow_synthetic_paths))
                rs.synthetic_marker = item.get("marker", rs.synthetic_marker)
                continue
            rs.rules.append(
                Rule(
                    id=item["id"],
                    severity=item.get("severity", "medium"),
                    kind=item["kind"],
                    description=item.get("description", ""),
                    skill=skill,
                    pattern=item.get("pattern", ""),
                    check=item.get("check", ""),
                    scope=tuple(item.get("scope", ["*"])),
                    exclude=tuple(item.get("exclude", [])),
                    allow_synthetic=bool(item.get("allow_synthetic", False)),
                    fix=item.get("fix", ""),
                    phrases=tuple(item.get("phrases", [])),
                )
            )
    return rs


def _match(path: str, globs: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in globs)


def _in_scope(rule: Rule, rel: str) -> bool:
    return _match(rel, rule.scope) and not _match(rel, rule.exclude)


def _is_synthetic_allowed(rs: RuleSet, rel: str, text: str) -> bool:
    return _match(rel, rs.allow_synthetic_paths) and rs.synthetic_marker in text


# ---------------------------------------------------------------- regex scanning
def scan_text(
    rs: RuleSet,
    rel_path: str,
    text: str,
    severities: set[str] | None = None,
    marker_text: str | None = None,
) -> list[Finding]:
    """Regex-kind rules over a text blob (used by hooks on proposed content).

    marker_text: text searched for the SYNTHETIC marker (defaults to text); lets an Edit's
    new_string be judged against the marker in the whole existing file.
    """
    rel = rel_path.replace("\\", "/")
    findings: list[Finding] = []
    synthetic_ok = _is_synthetic_allowed(rs, rel, marker_text if marker_text is not None else text)
    for rule in rs.by_kind("regex"):
        if severities and rule.severity not in severities:
            continue
        if not _in_scope(rule, rel):
            continue
        if rule.allow_synthetic and synthetic_ok:
            continue
        rx = re.compile(rule.pattern)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                findings.append(Finding(rule.id, rule.severity, rel, lineno, rule.description, rule.fix))
    return findings


def scan_phrases(rs: RuleSet, text: str) -> list[str]:
    """Forbidden-phrase scan for generated output (validator G5). Returns matched rule patterns' ids."""
    hits: list[str] = []
    for rule in rs.by_kind("phrases"):
        for pat in rule.phrases:
            if re.search(pat, text):
                hits.append(rule.id)
                break
    return hits


# ---------------------------------------------------------------- project scanning
def iter_project_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts) or rel_parts[0] == "logs":
            continue
        if p.suffix not in TEXT_SUFFIXES:
            continue
        try:
            if p.stat().st_size > MAX_BYTES:
                continue
        except OSError:
            continue
        yield p


def scan_project(root: Path | None = None, rs: RuleSet | None = None) -> list[Finding]:
    from review import static_checks  # local import: avoids cycle

    root = root or project_root()
    rs = rs or load_rules(root)
    findings: list[Finding] = []
    ast_rules = rs.by_kind("ast")
    for path in iter_project_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        findings.extend(scan_text(rs, rel, text))
        if path.suffix == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                findings.append(Finding("SYS-SYNTAX", "high", rel, exc.lineno or 1, "Python syntax error"))
                continue
            for rule in ast_rules:
                if not _in_scope(rule, rel):
                    continue
                fn: Callable | None = static_checks.AST_CHECKS.get(rule.check)
                if fn is None:
                    findings.append(Finding(rule.id, "low", rel, 1, f"unknown ast check '{rule.check}'"))
                    continue
                for lineno, msg in fn(tree, rel):
                    findings.append(Finding(rule.id, rule.severity, rel, lineno, msg or rule.description, rule.fix))
    for rule in rs.by_kind("check"):
        fn = static_checks.PROJECT_CHECKS.get(rule.check)
        if fn is None:
            findings.append(Finding(rule.id, "low", "-", 1, f"unknown project check '{rule.check}'"))
            continue
        for rel, lineno, msg in fn(root):
            findings.append(Finding(rule.id, rule.severity, rel, lineno, msg or rule.description, rule.fix))
    findings.sort(key=lambda f: (SEVERITY_ORDER.get(f.severity, 9), f.path, f.line, f.rule_id))
    return findings


def blocking(findings: list[Finding], levels: tuple[str, ...] = ("critical", "high")) -> list[Finding]:
    return [f for f in findings if f.severity in levels]


def at_or_above(findings: list[Finding], level: str = "high") -> list[Finding]:
    """Findings at `level` or WORSE (critical > high > medium > low > info)."""
    cut = SEVERITY_ORDER[level]
    return [f for f in findings if SEVERITY_ORDER.get(f.severity, 9) <= cut]
