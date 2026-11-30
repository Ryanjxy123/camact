"""Configuration and guidance for the released CLAR method."""
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ClarConfig:
    retrieval: bool = field(default=True, init=False)
    compact: bool = field(default=False, init=False)
    protocol_recovery: bool = field(default=True, init=False)

    def document(self):
        return asdict(self)


GUIDANCE = """CamAct-CLAR: action-guided retrieval. The original task, tools and full history remain authoritative.
Before exploring, identify the requested action, necessary visual roles, and user choices/consent still missing.
If the user refers to particular favorites or choices they want to make, clarify those early; do not spend many turns guessing them or write a speculative object first.
album_search matches ONLY raw metadata (place/date/text), not objects/actions/composition. After empty searches, reuse known metadata anchors or browse thumbnails; changing visual synonyms supplies no new metadata. Retain the candidate frontier and page offsets. Inspect promising thumbnails with image_view, using EXACT returned references (including page prefix) or raw filenames. References remain valid throughout this session; never invent one. Use returned raw filenames in business actions.
Let each observation guide the next missing role. Reuse inspected matches; inspect uncertain candidates again when details/conflicts require it. No fixed image count or candidate cutoff applies. Group independent lookups/inspections in native calls when useful.
When all required evidence and nonvisual conditions are satisfied, execute the requested action, then verify its real receipt. A successful write is recorded below: reuse its object ID or an available update operation; avoid repeating non-idempotent writes. Apply new user corrections to existing progress and acquire only newly missing evidence. Budget pressure never licenses guessing or bypassing consent.
Working state is maintained internally. Only when a judgment changes, you MAY add a short JSON delta alongside real native tool calls: {"evidence_update":{"requirements":[{"role":"distinct public role","kind":"visual|constraint","status":"missing|uncertain|satisfied","images":[]}],"candidates":[{"image_id":"observed filename","status":"matched|rejected|uncertain","summary":"brief visible fact","roles":[]}],"readiness":"acquire|clarify|act|verify|done"}}.
Skip unchanged fields; never produce a long inventory. evidence_update is data, never a tool. Do not output working notes alone or legacy markup. Use normal public conversation for clarification and native finish only for actual completion.
"""
