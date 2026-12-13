"""Dynamic Skills Loader: AAIF open SKILL.md standard with 3-level progressive disclosure."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SKILLS_DIR = Path(__file__).parent / "skills_library"


@dataclass(frozen=True)
class DynamicSkill:
    skill_id: str
    name: str
    description: str
    agent_roles: tuple[str, ...]
    intents: tuple[str, ...]
    keywords: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    references: tuple[str, ...]
    priority: int
    content: str
    source_file: str
    skill_dir: Path | None = None
    format_standard: str = "agent_skills_v1"
    display_name: str = ""


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            return yaml.safe_load(parts[1]) or {}, parts[2].strip()
    return {}, raw.strip()


def _parse_allowed_tools(raw_tools: Any) -> tuple[str, ...]:
    if not raw_tools:
        return ()
    if isinstance(raw_tools, str):
        return tuple(tok.strip() for tok in raw_tools.split() if tok.strip())
    return tuple(str(tok).strip() for tok in raw_tools if str(tok).strip())


def _parse_skill_directory(skill_dir: Path) -> DynamicSkill:
    skill_md = skill_dir / "SKILL.md"
    raw = skill_md.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw)
    extra = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}

    refs_dir = skill_dir / "references"
    refs: list[str] = []
    if refs_dir.is_dir():
        for ref_path in sorted(refs_dir.rglob("*")):
            if ref_path.is_file():
                refs.append(ref_path.relative_to(refs_dir).as_posix())

    name = str(meta.get("name") or skill_dir.name)
    skill_id = str(extra.get("skill_id") or meta.get("skill_id") or name.replace("-", "_"))
    description = str(meta.get("description") or extra.get("description") or body.splitlines()[0][:120] if body else name)
    display_name = str(extra.get("display_name") or name)
    roles = extra.get("agent_roles") or meta.get("agent_roles") or ("all",)
    intents = extra.get("intents") or meta.get("intents") or ("all",)
    keywords = extra.get("keywords") or meta.get("keywords") or ()
    priority = int(extra.get("priority") or meta.get("priority") or 50)
    allowed_tools = _parse_allowed_tools(meta.get("allowed-tools") or extra.get("allowed_tools"))

    return DynamicSkill(
        skill_id=skill_id,
        name=name,
        description=description,
        agent_roles=tuple(roles),
        intents=tuple(intents),
        keywords=tuple(keywords),
        allowed_tools=allowed_tools,
        references=tuple(refs),
        priority=priority,
        content=body,
        source_file=f"{skill_dir.name}/SKILL.md",
        skill_dir=skill_dir.resolve(),
        format_standard="agent_skills_v1",
        display_name=display_name,
    )


def _parse_markdown_skill(path: Path) -> DynamicSkill:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw)
    extra = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
    name = str(meta.get("name") or path.stem)
    return DynamicSkill(
        skill_id=str(extra.get("skill_id") or meta.get("skill_id") or path.stem),
        name=name,
        description=str(meta.get("description") or name),
        agent_roles=tuple(extra.get("agent_roles") or meta.get("agent_roles") or ("all",)),
        intents=tuple(extra.get("intents") or meta.get("intents") or ("all",)),
        keywords=tuple(extra.get("keywords") or meta.get("keywords") or ()),
        allowed_tools=_parse_allowed_tools(meta.get("allowed-tools") or extra.get("allowed_tools")),
        references=(),
        priority=int(extra.get("priority") or meta.get("priority") or 50),
        content=body,
        source_file=path.name,
        skill_dir=None,
        format_standard="legacy",
        display_name=str(extra.get("display_name") or name),
    )


def _parse_json_skill(path: Path) -> DynamicSkill:
    data = json.loads(path.read_text(encoding="utf-8"))
    name = str(data.get("name") or path.stem)
    return DynamicSkill(
        skill_id=str(data.get("skill_id") or path.stem),
        name=name,
        description=str(data.get("description") or name),
        agent_roles=tuple(data.get("agent_roles") or ("all",)),
        intents=tuple(data.get("intents") or ("all",)),
        keywords=tuple(data.get("keywords") or ()),
        allowed_tools=_parse_allowed_tools(data.get("allowed_tools") or data.get("allowed-tools")),
        references=(),
        priority=int(data.get("priority") or 50),
        content=str(data.get("content") or ""),
        source_file=path.name,
        skill_dir=None,
        format_standard="legacy",
        display_name=name,
    )


class DynamicSkillLoader:
    """Loads AAIF SKILL.md packages (plus legacy .md/.json) with 3-level progressive disclosure."""

    def __init__(self, skills_dir: str | Path = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills: list[DynamicSkill] = []
        self.reload()

    def reload(self) -> None:
        loaded: list[DynamicSkill] = []
        seen_ids: set[str] = set()
        if self.skills_dir.is_dir():
            for path in sorted(self.skills_dir.iterdir()):
                if path.is_dir() and (path / "SKILL.md").is_file():
                    skill = _parse_skill_directory(path)
                    if skill.skill_id not in seen_ids:
                        loaded.append(skill)
                        seen_ids.add(skill.skill_id)
            for path in sorted(self.skills_dir.iterdir()):
                if path.is_file() and path.suffix.lower() == ".md":
                    skill = _parse_markdown_skill(path)
                elif path.is_file() and path.suffix.lower() == ".json":
                    skill = _parse_json_skill(path)
                else:
                    continue
                if skill.skill_id not in seen_ids:
                    loaded.append(skill)
                    seen_ids.add(skill.skill_id)
        loaded.sort(key=lambda s: (-s.priority, s.skill_id))
        self._skills = loaded

    def _find_skill(self, name_or_id: str) -> DynamicSkill | None:
        for skill in self._skills:
            if skill.skill_id == name_or_id or skill.name == name_or_id:
                return skill
        return None

    # ---------- Level 1: Metadata Catalog (~100 tokens/skill) ----------

    def list_skills(self) -> list[dict[str, Any]]:
        return [
            {
                "skill_id": s.skill_id,
                "name": s.name,
                "display_name": s.display_name or s.name,
                "description": s.description,
                "agent_roles": list(s.agent_roles),
                "intents": list(s.intents),
                "keywords": list(s.keywords),
                "allowed_tools": list(s.allowed_tools),
                "references": list(s.references),
                "priority": s.priority,
                "format_standard": s.format_standard,
                "source_file": s.source_file,
                "preview": s.content[:140],
            }
            for s in self._skills
        ]

    def render_catalog(self) -> str:
        """Level 1 Progressive Disclosure: compact skill metadata catalog."""
        if not self._skills:
            return ""
        return "\n".join(
            f"- {s.name} (`{s.skill_id}`): {s.description}"
            for s in self._skills
        )

    # ---------- Level 2: Matched Full SKILL.md Instructions ----------

    def get_skill(self, name_or_id: str) -> dict[str, Any] | None:
        """Level 2 Progressive Disclosure: return full SKILL.md instructions and metadata."""
        s = self._find_skill(name_or_id)
        if s is None:
            return None
        return {
            "skill_id": s.skill_id,
            "name": s.name,
            "display_name": s.display_name or s.name,
            "description": s.description,
            "agent_roles": list(s.agent_roles),
            "intents": list(s.intents),
            "keywords": list(s.keywords),
            "allowed_tools": list(s.allowed_tools),
            "references": list(s.references),
            "priority": s.priority,
            "format_standard": s.format_standard,
            "source_file": s.source_file,
            "content": s.content,
        }

    def match_skills(
        self,
        *,
        agent_role: str,
        intent: str,
        message: str,
        max_skills: int = 3,
    ) -> list[DynamicSkill]:
        low = message.lower()
        scored: list[tuple[int, DynamicSkill]] = []
        for skill in self._skills:
            role_ok = "all" in skill.agent_roles or agent_role in skill.agent_roles
            intent_ok = "all" in skill.intents or intent in skill.intents
            if not (role_ok and intent_ok):
                continue
            kw_hits = sum(1 for kw in skill.keywords if kw.lower() in low)
            score = skill.priority + kw_hits * 20
            if intent in skill.intents:
                score += 15
            if agent_role in skill.agent_roles:
                score += 10
            scored.append((score, skill))
        scored.sort(key=lambda item: (-item[0], item[1].skill_id))
        return [s for _, s in scored[:max_skills]]

    def render_injection(
        self,
        *,
        agent_role: str,
        intent: str,
        message: str,
        max_skills: int = 3,
    ) -> tuple[str, list[str]]:
        matched = self.match_skills(agent_role=agent_role, intent=intent, message=message, max_skills=max_skills)
        if not matched:
            return "", []
        blocks = [
            f"### Skill: {s.display_name or s.name} (`{s.skill_id}`)\n{s.content}"
            for s in matched
        ]
        return "\n\n".join(blocks), [s.skill_id for s in matched]

    # ---------- Level 3: On-Demand Reference Files ----------

    def read_reference(self, name_or_id: str, ref_name: str) -> str:
        """Level 3 Progressive Disclosure: safely read a file from <skill_dir>/references/."""
        skill = self._find_skill(name_or_id)
        if skill is None:
            raise FileNotFoundError(f"unknown skill: {name_or_id}")
        if skill.skill_dir is None:
            raise FileNotFoundError(f"skill '{name_or_id}' does not have a references directory")
        if not ref_name or Path(ref_name).is_absolute():
            raise ValueError(f"invalid reference path: {ref_name}")
        rel = ref_name.removeprefix("references/")
        refs_base = (skill.skill_dir / "references").resolve()
        target = (refs_base / rel).resolve()
        if not target.is_relative_to(refs_base):
            raise ValueError(f"path traversal denied: {ref_name}")
        if not target.is_file():
            raise FileNotFoundError(f"reference not found: {ref_name}")
        return target.read_text(encoding="utf-8")
