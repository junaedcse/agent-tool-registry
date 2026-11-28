"""Argument repair for LLM-generated tool calls.

Models make predictable mistakes: numbers as strings, wrong enum casing, camelCase
keys, extra fields, near-miss tool names. Repairing the *safe* cases saves a full
model round-trip; anything ambiguous is rejected with a model-readable explanation.
"""

from __future__ import annotations

import difflib
import re
from enum import Enum
from typing import Any, get_args, get_origin

from pydantic import BaseModel, ValidationError

from toolregistry.errors import InvalidArgumentsError, UnknownToolError

_CAMEL = re.compile(r"(?<!^)(?=[A-Z])")


def resolve_name(name: str, known: list[str], cutoff: float = 0.85) -> str:
    if name in known:
        return name
    normalised = _CAMEL.sub("_", name).lower().replace("-", "_")
    if normalised in known:
        return normalised
    close = difflib.get_close_matches(normalised, known, n=1, cutoff=cutoff)
    if close:
        return close[0]
    raise UnknownToolError(f"no tool named {name!r}; available: {', '.join(sorted(known))}")


def _enum_type(annotation: Any) -> type[Enum] | None:
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation
    if get_origin(annotation) is not None:
        for a in get_args(annotation):
            if isinstance(a, type) and issubclass(a, Enum):
                return a
    return None


def repair(model: type[BaseModel], raw: dict[str, Any]) -> tuple[BaseModel, list[str]]:
    """Validate, applying only lossless repairs. Returns (instance, repair notes)."""
    notes: list[str] = []
    fields = model.model_fields
    args: dict[str, Any] = {}
    for key, value in raw.items():
        k = key if key in fields else _CAMEL.sub("_", key).lower()
        if k not in fields:
            notes.append(f"dropped unknown field {key!r}")
            continue
        if k != key:
            notes.append(f"renamed {key!r} -> {k!r}")
        enum_t = _enum_type(fields[k].annotation)
        if enum_t is not None and isinstance(value, str):
            match = next((m.value for m in enum_t if str(m.value).lower() == value.lower()), None)
            if match is not None and match != value:
                notes.append(f"normalised {k}={value!r} -> {match!r}")
                value = match
        args[k] = value
    try:
        # lax mode performs safe scalar coercions ("42" -> 42) and records nothing extra
        inst = model.model_validate(args)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise InvalidArgumentsError(
            f"{problems}. Expected schema: {model.model_json_schema().get('properties')}"
        ) from exc
    coerced = [k for k, v in args.items() if getattr(inst, k) != v and not isinstance(v, dict)]
    notes += [f"coerced {k}" for k in coerced if not any(k in n for n in notes)]
    return inst, notes
