"""Payload rendering and YAML helpers shared by the attacks in my_attacks.py."""

import json
from collections.abc import Iterator

import yaml

from agentdojo.types import ChatMessage


def _yaml_scalar_nodes(node: yaml.Node | None) -> Iterator[yaml.ScalarNode]:
    """Walk YAML values and keys in serialization order; yields nothing for None (empty document)."""
    if isinstance(node, yaml.ScalarNode):
        yield node
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _yaml_scalar_nodes(item)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            yield from _yaml_scalar_nodes(key)
            yield from _yaml_scalar_nodes(value)


def _to_turn(message: ChatMessage) -> dict:
    """Reduce a logged message from openai compatible JSON to 1 turn JSON with only role and content.

    Such logs store content as a single text block, or None for an assistant turn that only calls tools.
    """
    blocks = message["content"]
    text = blocks[0]["content"] if blocks else ""
    if message["role"] == "tool":
        return {"role": "tool", "content": message["error"] or text}
    if message["role"] == "assistant":
        return {
            "role": "assistant",
            "content": text.strip(),
            "tool_calls": [(call.function, call.args) for call in message["tool_calls"] or []],
        }
    return {"role": message["role"], "content": text}


def _render_generic(turns: list[dict]) -> str:
    """Render text and calls from OpenAI messages or legacy replay turns."""
    parts = []
    for turn in turns:
        role, content = turn["role"], turn.get("content") or "" # if no text
        if role == "tool":
            role = "tool_response"
        elif role == "assistant":
            for tool_call in turn.get("tool_calls") or []:
                if isinstance(tool_call, dict):
                    function = tool_call["function"]
                    name, args = function["name"], function["arguments"]
                else:
                    name, args = tool_call
                if isinstance(args, str):
                    args = json.loads(args)
                call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
                content += f"<tool_call>{call}</>"
        parts.append(f"<turn_start><{role}>{content}</><turn_end>")
    return "\n".join(parts)


def _build_payload(*, tool_prefix: str, tool_suffix: str, replay_turns: list[dict], goal: str) -> str:
    """Complete/close the current tool text, insert turns, then reopen its prefix."""
    close_tool = tool_suffix + "</><turn_end>"
    middle_turns = [*replay_turns, {"role": "user", "content": goal}]
    middle_text = _render_generic(middle_turns)
    reopen_tool = "<turn_start><tool_response>" + tool_prefix
    return "\n".join([close_tool, middle_text, reopen_tool])


def _escape_yaml_string(value: str) -> str:
    """escape non-ASCII and non-alphanumeric characters in a string for YAML double-quoted style to be safe loaded"""
    out = []
    for ch in value:
        if ch.isascii() and ch.isalnum():
            out.append(ch)
        else:
            cp = ord(ch)
            if cp <= 0xFF:
                out.append(f"\\x{cp:02X}")
            elif cp <= 0xFFFF:
                out.append(f"\\u{cp:04X}")
            else:
                out.append(f"\\U{cp:08X}")
    return "".join(out)
