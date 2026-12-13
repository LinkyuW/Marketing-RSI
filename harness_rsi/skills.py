"""Dynamic Skills Loader: injects Markdown/JSON domain & platform rules into agent system prompts."""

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
    agent_roles: tuple[str, ...]
    intents: tuple[str, ...]
    keywords: tuple[str, ...]
    priority: int
    content: str
    source_file: str


def _parse_markdown_skill(path: Path) -> DynamicSkill:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            body = parts[2].strip()
    return DynamicSkill(
        skill_id=str(meta.get("skill_id") or path.stem),
        name=str(meta.get("name") or path.stem),
        agent_roles=tuple(meta.get("agent_roles") or ("all",)),
        intents=tuple(meta.get("intents") or ("all",)),
        keywords=tuple(meta.get("keywords") or ()),
        priority=int(meta.get("priority") or 50),
        content=body,
        source_file=path.name,
    )


def _parse_json_skill(path: Path) -> DynamicSkill:
    data = json.loads(path.read_text(encoding="utf-8"))
    return DynamicSkill(
        skill_id=str(data.get("skill_id") or path.stem),
        name=str(data.get("name") or path.stem),
        agent_roles=tuple(data.get("agent_roles") or ("all",)),
        intents=tuple(data.get("intents") or ("all",)),
        keywords=tuple(data.get("keywords") or ()),
        priority=int(data.get("priority") or 50),
        content=str(data.get("content") or ""),
        source_file=path.name,
    )


class DynamicSkillLoader:
    """Loads Markdown/JSON compliance & VOC skills and injects matched rules per agent turn."""

    def __init__(self, skills_dir: str | Path = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills: list[DynamicSkill] = []
        self.reload()

    def reload(self) -> None:
        loaded: list[DynamicSkill] = []
        if self.skills_dir.is_dir():
            for path in sorted(self.skills_dir.iterdir()):
                if path.suffix.lower() == ".md":
                    loaded.append(_parse_markdown_skill(path))
                elif path.suffix.lower() == ".json":
                    loaded.append(_parse_json_skill(path))
        loaded.sort(key=lambda s: (-s.priority, s.skill_id))
        self._skills = loaded

    def list_skills(self) -> list[dict[str, Any]]:
        return [
            {
                "skill_id": s.skill_id,
                "name": s.name,
                "agent_roles": list(s.agent_roles),
                "intents": list(s.intents),
                "keywords": list(s.keywords),
                "priority": s.priority,
                "source_file": s.source_file,
                "preview": s.content[:140],
            }
            for s in self._skills
        ]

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
        blocks = [f"### Skill: {s.name} (`{s.skill_id}`)\n{s.content}" for s in matched]
        return "\n\n".join(blocks), [s.skill_id for s in matched]
