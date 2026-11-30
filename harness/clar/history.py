"""Protocol-preserving projection. The canonical history is never mutated."""
from __future__ import annotations

def validate_history(history: list[dict]) -> None:
    pending: set[str] = set()
    for item in history:
        if item["role"] == "tool":
            identifier = item.get("tool_call_id")
            if identifier not in pending:
                raise ValueError("Tool result without its pending call: " + str(identifier))
            pending.remove(identifier)
            continue
        if pending:
            raise ValueError("Message interrupts incomplete tool-call batch: " + str(sorted(pending)))
        if item["role"] == "assistant":
            for call in item.get("tool_calls", []):
                identifier = call.get("id")
                if not identifier or identifier in pending:
                    raise ValueError("Missing or duplicated tool-call ID in one batch")
                pending.add(identifier)
    if pending:
        raise ValueError("Unresolved tool calls at model request boundary")


def image_parts(history: list[dict]) -> int:
    return sum(block.get("type") == "image_url" for item in history
               for block in item.get("content", []) if isinstance(block, dict))

