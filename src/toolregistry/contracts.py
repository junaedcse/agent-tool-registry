"""Tool contracts: typed inputs/outputs, scopes, side-effect declaration, versioning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class Scope(StrEnum):
    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]
    scope: Scope = Scope.READ
    side_effects: bool = False  # True -> idempotency keys enforced
    requires_approval: bool = False  # True -> human approval token needed
    timeout_s: float = 5.0
    version: str = "1.0.0"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def json_schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.json_schema(),
            },
        }

    def mcp(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.json_schema(),
            "annotations": {
                "readOnlyHint": not self.side_effects,
                "destructiveHint": self.scope is Scope.ADMIN,
                "idempotentHint": not self.side_effects,
            },
        }
