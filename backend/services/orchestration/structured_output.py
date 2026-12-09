"""Making structured replies from models without an enforced schema mode usable.

Qwen on Groq has no strict schema mode, so a reply can come back as almost-JSON: bare keys,
single quotes, a trailing comma, a missing closing brace, code fences or a <think> block. Groq
rejects such a reply with `json_validate_failed` but returns the text in `failed_generation`.
Repairing it locally saves a second request in most cases; the call is retried only when repair
fails.
"""

import difflib
import json
import re
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BARE_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)")
_STRAY_LABEL_RE = re.compile(r'^\{\s*[A-Za-z_]+\s*:\s*(?=\{|"[A-Za-z_]+"\s*:)')
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def failed_generation_text(exc: Exception) -> Optional[str]:
    """The model's rejected reply that Groq returns with a json_validate_failed error."""
    text = str(exc)
    idx = text.find('"failed_generation"')
    if idx < 0:
        return None
    start = text.find('"', text.find(":", idx) + 1)
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None
    return value if isinstance(value, str) else None


def _balance(text: str) -> str:
    """Closes an unterminated string, arrays and objects at the end of a truncated reply."""
    stack: List[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack and stack[-1] == ch:
            stack.pop()
    out = text + ('"' if in_str else "")
    out = re.sub(r"[,:]\s*$", "", out)
    return out + "".join(reversed(stack))


def _fix_syntax(text: str) -> str:
    text = _STRAY_LABEL_RE.sub("{", text, count=1)
    out = _BARE_KEY_RE.sub(r'\1"\2"\3', text)
    if '"' not in out and "'" in out:
        out = out.replace("'", '"')
    out = re.sub(r"\bTrue\b", "true", out)
    out = re.sub(r"\bFalse\b", "false", out)
    out = re.sub(r"\bNone\b", "null", out)
    return _TRAILING_COMMA_RE.sub(r"\1", out)


def repair_json(raw: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of almost-JSON into a dict, or None if it cannot be saved."""
    text = _FENCE_RE.sub("", _THINK_RE.sub("", raw or "").strip()).strip()
    start = text.find("{")
    if start < 0:
        return None
    text = text[start:]
    candidates = [text]
    end = text.rfind("}")
    if end > 0:
        candidates.insert(0, text[: end + 1])
    for cand in candidates:
        fixed = _fix_syntax(cand)
        for attempt in (cand, fixed, _balance(fixed)):
            try:
                obj = json.loads(attempt)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


_TOOL_PARAM_RE = re.compile(r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_xml_tool_call(raw: str) -> Optional[Dict[str, Any]]:
    """Qwen's native tool-call text (<function=...><parameter=name>value</parameter>...) as a dict.
    Groq reports it as tool_use_failed when the function name is slightly off, but the arguments
    are intact."""
    if "<parameter=" not in (raw or ""):
        return None
    args: Dict[str, Any] = {}
    for name, value in _TOOL_PARAM_RE.findall(raw):
        try:
            args[name] = json.loads(value)
        except ValueError:
            args[name] = value
    return args or None


def _closest(name: str, options: List[str]) -> Optional[str]:
    hits = difflib.get_close_matches(name, options, n=1, cutoff=0.6)
    return hits[0] if hits else None


def conform_to_schema(obj: Any, schema: Dict[str, Any]) -> Any:
    """Fixes small structural slips against the (inlined) JSON schema:
    - a misspelled key is renamed to the schema field it most resembles (or, for an enum field,
      to the unknown key whose value is one of the enum's values);
    - a list or object sent as a JSON string is decoded;
    - a number written as a string ("t1", "2") becomes an integer;
    - a list item missing an integer `id` gets its 1-based position."""
    kind = schema.get("type")
    if isinstance(obj, str) and kind in ("array", "object"):
        try:
            obj = json.loads(obj)
        except ValueError:
            decoded = repair_json(obj)
            obj = decoded if decoded is not None else obj
    if isinstance(obj, dict) and "properties" in schema:
        props = schema["properties"]
        unknown = [k for k in obj if k not in props]
        missing = [k for k in props if k not in obj]
        renames: Dict[str, str] = {}
        for key in unknown:
            target = _closest(key, missing)
            if target is None:
                target = next((m for m in missing if obj[key] in (props[m].get("enum") or [])), None)
            if target:
                renames[key] = target
                missing.remove(target)
        out: Dict[str, Any] = {}
        for key, value in obj.items():
            name = renames.get(key, key)
            if name in props:
                out[name] = conform_to_schema(value, props[name])
        return out
    if isinstance(obj, list) and isinstance(schema.get("items"), dict):
        items = [conform_to_schema(v, schema["items"]) for v in obj]
        if schema["items"].get("properties", {}).get("id", {}).get("type") == "integer":
            items = [{"id": i, **v} if isinstance(v, dict) and "id" not in v else v for i, v in enumerate(items, 1)]
        return items
    if kind == "integer" and isinstance(obj, str):
        digits = re.search(r"\d+", obj)
        return int(digits.group()) if digits else obj
    return obj


def parse_structured_reply(raw: Optional[str], response_model: Type[T]) -> Optional[T]:
    """Validates a reply against response_model. Tries it as returned, then repaired almost-JSON,
    then Qwen's XML tool-call text, then the repaired object conformed to the schema."""
    if not raw:
        return None
    try:
        obj: Any = json.loads(raw)
    except ValueError:
        obj = parse_xml_tool_call(raw) or repair_json(raw)
    if not isinstance(obj, dict):
        return None
    # Conformed first: a valid reply with a misspelled optional key would otherwise validate with
    # that field silently left at its default.
    for candidate in (conform_to_schema(obj, flat_schema(response_model)), obj):
        try:
            return response_model.model_validate(candidate)
        except Exception:
            continue
    return None


def flat_schema(response_model: Type[BaseModel]) -> Dict[str, Any]:
    """The model's JSON schema with $defs inlined, nullable unions collapsed, and titles, defaults
    and (when the prompt already explains the fields) descriptions removed. Only fields without a
    default stay required, so the model can leave optional fields out instead of filling each one.
    A model with `schema_require_all = True` lists every field as required instead: small
    classifiers whose defaults are real answers (department="Engineering", actions=[]) would
    otherwise get those defaults whenever Qwen sends only the required core."""
    schema = response_model.model_json_schema()
    defs = schema.pop("$defs", {})
    drop = {"title", "default"}
    if getattr(response_model, "schema_described_in_prompt", False):
        drop.add("description")

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(defs[node["$ref"].split("/")[-1]])
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            if len(options) == 1:
                merged = {k: v for k, v in node.items() if k != "anyOf"}
                merged.update(options[0])
                return walk(merged)
        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k == "properties":
                out[k] = {name: walk(sub) for name, sub in v.items()}
            elif k not in drop:
                out[k] = walk(v)
        return out

    flat = walk(schema)
    if getattr(response_model, "schema_require_all", False):
        _require_all(flat)
    return flat


def _require_all(node: Any) -> None:
    if isinstance(node, list):
        for v in node:
            _require_all(v)
    elif isinstance(node, dict):
        if isinstance(node.get("properties"), dict):
            node["required"] = list(node["properties"])
        for v in node.values():
            _require_all(v)
