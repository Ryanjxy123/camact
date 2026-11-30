"""Only public messages, model-authored facts and actual tool observations enter here.

No task loader, private spec, evaluator or album filesystem access is available.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any

IMAGE = re.compile(r"(?<![\w/])[^\s\"'<>/\\,\[\]{}:]+\.(?:jpg|jpeg|png|webp)\b", re.I)
NOTES = re.compile(r"<clar>\s*(\{.*?\})\s*</clar>", re.S)
READ_TOOLS = {"album_search", "album_browse", "album_get_metadata", "image_view", "inspect_image",
              "people_search", "person_view_reference", "relationship_lookup", "owner_profile_view"}


def image_names(value) -> set[str]:
    if isinstance(value, str):
        return set(IMAGE.findall(value))
    if isinstance(value, dict):
        return set().union(*(image_names(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(image_names(v) for v in value)) if value else set()
    return set()


@dataclass
class Candidate:
    image_id: str
    sources: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    returned: bool = False
    inspected: bool = False
    inspected_turns: list[int] = field(default_factory=list)
    role_assignment: list[str] = field(default_factory=list)
    match_status: str = "possible"
    summary: str = ""
    release: bool = False
    selected: bool = False
    used_in_action: list[dict] = field(default_factory=list)
    judgment_source: str | None = None


class EvidenceState:
    def __init__(self, public_goal: str, trace):
        self.public_goal = public_goal
        self.trace = trace
        self.frontier: dict[str, Candidate] = {}
        self.aliases: dict[str, str] = {}
        self.pages: dict[str, dict] = {}
        self.requirements: dict[str, dict] = {}
        self.action_goal = ""
        self.resolved_constraints: list = []
        self.unresolved_constraints: list = []
        self.missing_evidence: list = []
        self.readiness = "unknown"
        self.next_reason = ""
        self.searches: list[dict] = []
        self.actions: list[dict] = []
        self.released_pages: set[str] = set()
        self.public_context_revision = 0
        self.plan_context_revision = -1

    def observe_user(self, content: str) -> None:
        if content.strip():
            self.public_context_revision += 1
            self.trace.diagnostic("public_constraints_updated", revision=self.public_context_revision,
                                  source="actual_user_or_simulator_message")

    def candidate(self, image: str) -> Candidate:
        return self.frontier.setdefault(image, Candidate(image))

    def observe_tool(self, name: str, arguments: dict, response: dict, turn: int) -> None:
        result = response.get("result", {})
        if not isinstance(result, dict):
            return
        ok = response.get("ok") is True
        if ok and name in {"thread_get", "threads_list"}:
            self.public_context_revision += 1
        if ok and name in {"album_search", "album_browse"}:
            photos = result.get("photos", [])
            page = result.get("page_ref")
            for photo in photos:
                image = photo.get("image")
                if not isinstance(image, str):
                    continue
                candidate = self.candidate(image)
                source = {"tool": name, "arguments": arguments, "page_ref": page, "turn": turn}
                candidate.sources.append(source)
                candidate.metadata.update(photo)
                if photo.get("image_ref"):
                    self.aliases[photo["image_ref"]] = image
            if page:
                self.pages[page] = {"images": [p["image"] for p in photos], "turn": turn,
                                    "total": result.get("total"), "next_offset": result.get("next_offset")}
            if name == "album_search":
                event = {"arguments": arguments, "empty": not photos, "total": result.get("total"), "turn": turn}
                self.searches.append(event)
                self.trace.diagnostic("retrieval_feedback", **event)
        if ok and name in {"image_view", "inspect_image"}:
            image = result.get("image_id")
            if image:
                candidate = self.candidate(image)
                candidate.returned = any(b.get("type") == "image_url" for b in response.get("content", []))
                self.trace.diagnostic("image_returned", image_id=image, turn=turn,
                                      inspected=candidate.inspected, reinspection=candidate.inspected)
        if ok and name == "album_get_metadata":
            image = result.get("image", arguments.get("image"))
            if image:
                self.candidate(image).metadata.update(result)
        # Write-tool classification uses the actual task registry endpoint, supplied by runner.
        self.trace.diagnostic("frontier_update", tool=name, turn=turn, candidates=len(self.frontier))

    def observe_action(self, name: str, arguments: dict, response: dict, turn: int) -> None:
        event = {"tool": name, "turn": turn, "ok": response.get("ok"), "images": sorted(image_names(arguments))}
        self.actions.append(event)
        for image in event["images"]:
            candidate = self.candidate(image)
            candidate.selected = True
            if event["ok"]:
                candidate.used_in_action.append(event)
        self.trace.diagnostic("action_status", **event)

    def delivered(self, images: set[str], turn: int) -> None:
        for image in images:
            candidate = self.candidate(image)
            if candidate.returned:
                first = not candidate.inspected
                candidate.inspected = True
                candidate.inspected_turns.append(turn)
                self.trace.diagnostic("image_payload_delivered", image_id=image, turn=turn,
                                      first_observation=first)

    def model_note(self, text: str, turn: int, *, retrieval: bool) -> None:
        for match in NOTES.finditer(text):
            try:
                note = json.loads(match.group(1))
            except (ValueError, TypeError):
                self.trace.diagnostic("invalid_note", turn=turn)
                continue
            if not isinstance(note, dict):
                continue
            entries = note.get("candidates", [])
            for entry in entries if isinstance(entries, list) else []:
                if not isinstance(entry, dict):
                    continue
                if not isinstance(entry.get("image_id"), str):
                    continue
                image = self.aliases.get(entry["image_id"], entry["image_id"])
                candidate = self.frontier.get(image)
                if candidate is None or not candidate.inspected:
                    self.trace.diagnostic("unobserved_judgment_ignored", image_id=image, turn=turn)
                    continue
                old = asdict(candidate)
                status = entry.get("status", candidate.match_status)
                if isinstance(status, str) and status in {"possible", "matched", "rejected", "uncertain"}:
                    candidate.match_status = status
                if isinstance(entry.get("summary"), str):
                    candidate.summary = entry["summary"]
                if isinstance(entry.get("roles"), list):
                    candidate.role_assignment = [v for v in entry["roles"] if isinstance(v, str)]
                if type(entry.get("release")) is bool:
                    candidate.release = entry["release"]
                if candidate.match_status in {"uncertain", "possible"}:
                    candidate.release = False
                candidate.judgment_source = f"agent_note_turn_{turn}"
                self.trace.diagnostic("evidence_transition", image_id=image, turn=turn, before=old,
                                      after=asdict(candidate), epistemic_status="agent_judgment")
            pages = note.get("release_pages", [])
            for page in pages if isinstance(pages, list) else []:
                if isinstance(page, str) and page in self.pages:
                    self.released_pages.add(page)
            if retrieval:
                self._requirements(note, turn)

    def _requirements(self, note: dict, turn: int) -> None:
        if any(key in note for key in ("requirements", "resolved_constraints", "unresolved_constraints", "action_goal")):
            self.plan_context_revision = self.public_context_revision
        for key in ("action_goal", "next_reason"):
            if isinstance(note.get(key), str):
                setattr(self, key, note[key])
        for key in ("resolved_constraints", "unresolved_constraints", "missing_evidence"):
            if isinstance(note.get(key), list):
                setattr(self, key, note[key])
        if isinstance(note.get("readiness"), str) and note["readiness"] in {"acquire", "clarify", "act", "verify", "done"}:
            self.readiness = note["readiness"]
        requirements = note.get("requirements", [])
        for item in requirements if isinstance(requirements, list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("role"), str):
                continue
            proposed = item.get("images", [])
            images = [self.aliases.get(i, i) for i in proposed if isinstance(i, str)] if isinstance(proposed, list) else []
            observed = [i for i in images if i in self.frontier and self.frontier[i].inspected]
            status = item.get("status", "uncertain")
            if status == "satisfied" and (not images or len(observed) != len(images)):
                status = "uncertain"
            self.requirements[item["role"]] = {"role": item["role"], "description": item.get("description", ""),
                "images": observed, "status": status, "source": f"agent_note_turn_{turn}",
                "epistemic_status": "agent_judgment_not_ground_truth"}
        selected = note.get("selected_images")
        if isinstance(selected, list):
            selected = {self.aliases.get(i, i) for i in selected if isinstance(i, str)}
            for image, candidate in self.frontier.items():
                candidate.selected = image in selected
        self.trace.diagnostic("action_readiness", turn=turn, readiness=self.readiness,
            requirements=list(self.requirements.values()), missing=self.missing_evidence,
            unresolved_constraints=self.unresolved_constraints, next_reason=self.next_reason,
            enforcement="soft_guidance_only")

    def feedback(self, remaining_turns: int) -> dict:
        uninspected = [image for image, c in self.frontier.items() if not c.inspected]
        missing = [r for r in self.requirements.values() if r["status"] != "satisfied"]
        if self.public_context_revision > self.plan_context_revision and self.public_context_revision:
            strategy = "Integrate the new actual conversation/user constraints before relying on earlier readiness judgments."
        elif self.searches and self.searches[-1]["empty"]:
            strategy = "Empty metadata page: reconsider metadata anchors/new clues, browse or inspect candidates."
        elif missing and uninspected:
            strategy = "Unresolved roles and uninspected frontier: inspect relevant candidates or gather a missing clue."
        elif self.requirements and not missing and not self.unresolved_constraints:
            strategy = "Agent reports evidence resolved; prefer the requested action or necessary read-only verification."
        else:
            strategy = "Use the current public constraints and observation feedback to choose the next information need."
        result = {"action_goal": self.action_goal or "Use original user request",
                  "requirements": list(self.requirements.values()), "missing_evidence": self.missing_evidence,
                  "unresolved_constraints": self.unresolved_constraints, "remaining_agent_turns": remaining_turns,
                  "visual_operation_cap": None, "frontier_candidates": len(self.frontier),
                  "uninspected_count": len(uninspected), "readiness": self.readiness, "strategy": strategy,
                  "public_context_revision": self.public_context_revision,
                  "plan_context_revision": self.plan_context_revision,
                  "recent_search_feedback": self.searches[-2:], "recent_action_status": self.actions[-2:]}
        self.trace.diagnostic("retrieval_strategy", **result)
        return result

    def document(self) -> dict[str, Any]:
        return {"public_goal": self.public_goal, "action_goal": self.action_goal,
                "requirements": list(self.requirements.values()),
                "frontier": {i: asdict(c) for i, c in self.frontier.items()}, "pages": self.pages,
                "released_pages": sorted(self.released_pages), "readiness": self.readiness,
                "resolved_constraints": self.resolved_constraints,
                "unresolved_constraints": self.unresolved_constraints, "missing_evidence": self.missing_evidence,
                "actions": self.actions, "searches": self.searches}
