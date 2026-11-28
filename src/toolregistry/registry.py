"""The registry: one execution path for every agent tool call.

    call -> resolve name -> permission & approval -> repair/validate args
         -> idempotency check -> circuit breaker -> retry(handler) -> audit -> result

Errors never escape as exceptions to the agent loop; they come back as a ``ToolResult``
with a model-readable message, so the agent can self-correct instead of crashing.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool
from langsmith import traceable
from pydantic import BaseModel

from toolregistry.contracts import Scope, ToolSpec
from toolregistry.errors import (
    ApprovalRequiredError,
    PermissionDeniedError,
    ToolError,
    TransientToolError,
)
from toolregistry.repair import repair, resolve_name
from toolregistry.resilience import CircuitBreaker, RetryPolicy

# Propagated to backends like an ``Idempotency-Key`` header, so a side effect that commits
# and then times out is not repeated by the retry layer.
IDEMPOTENCY_KEY: ContextVar[str | None] = ContextVar("idempotency_key", default=None)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    scopes: frozenset[Scope] = frozenset({Scope.READ})
    idempotency_key: str | None = None
    approval_token: str | None = None
    session: str = "default"


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    attempts: int = 0
    repairs: list[str] = field(default_factory=list)
    deduplicated: bool = False
    tool: str | None = None


@dataclass
class AuditEntry:
    ts: float
    session: str
    tool: str | None
    ok: bool
    error_type: str | None
    attempts: int
    deduplicated: bool


class ToolRegistry:
    def __init__(
        self,
        retry: RetryPolicy | None = None,
        approver: Callable[[str, BaseModel], bool] | None = None,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._idempotency: dict[str, ToolResult] = {}
        self.retry = retry or RetryPolicy()
        self.approver = approver or (lambda token, args: False)
        self.audit: list[AuditEntry] = []

    # ------------------------------------------------------------ registration
    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} already registered")
        self._tools[spec.name] = spec
        self._breakers[spec.name] = CircuitBreaker()
        return spec

    def tool(
        self,
        *,
        input_model: type[BaseModel],
        scope: Scope = Scope.READ,
        side_effects: bool = False,
        requires_approval: bool = False,
        version: str = "1.0.0",
    ) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
        def deco(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
            self.register(
                ToolSpec(
                    fn.__name__,
                    (fn.__doc__ or "").strip(),
                    input_model,
                    fn,
                    scope,
                    side_effects,
                    requires_approval,
                    version=version,
                )
            )
            return fn

        return deco

    @property
    def specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def breaker(self, name: str) -> CircuitBreaker:
        return self._breakers[name]

    # --------------------------------------------------------------- execution
    @traceable(name="tool.execute", run_type="tool")
    def execute(self, call: ToolCall) -> ToolResult:
        result = self._execute(call)
        self.audit.append(
            AuditEntry(
                time.time(),
                call.session,
                result.tool,
                result.ok,
                result.error_type,
                result.attempts,
                result.deduplicated,
            )
        )
        return result

    def _execute(self, call: ToolCall) -> ToolResult:
        tool_name: str | None = None
        repairs: list[str] = []
        try:
            tool_name = resolve_name(call.name, list(self._tools))
            if tool_name != call.name:
                repairs.append(f"resolved tool {call.name!r} -> {tool_name!r}")
            spec = self._tools[tool_name]
            if spec.scope not in call.scopes:
                raise PermissionDeniedError(f"{tool_name} needs scope {spec.scope.value!r}")
            args, notes = repair(spec.input_model, call.args)
            repairs += notes
            if spec.requires_approval and not (
                call.approval_token and self.approver(call.approval_token, args)
            ):
                raise ApprovalRequiredError(f"{tool_name} requires human approval for {args!r}")
            key = self._key(spec, args, call) if spec.side_effects else None
            if key and key in self._idempotency:
                cached = self._idempotency[key]
                return ToolResult(
                    cached.ok,
                    cached.output,
                    attempts=0,
                    repairs=repairs,
                    deduplicated=True,
                    tool=tool_name,
                )
            breaker = self._breakers[tool_name]

            def attempt() -> Any:
                breaker.guard()
                try:
                    out = spec.handler(args)
                except TransientToolError:
                    breaker.failure()
                    raise
                breaker.success()
                return out

            token = IDEMPOTENCY_KEY.set(key)
            try:
                output, attempts = self.retry.run(attempt)
            finally:
                IDEMPOTENCY_KEY.reset(token)
            result = ToolResult(True, output, attempts=attempts, repairs=repairs, tool=tool_name)
            if key:
                self._idempotency[key] = result
            return result
        except ToolError as exc:
            return ToolResult(
                False,
                error=exc.for_model(),
                error_type=type(exc).__name__,
                repairs=repairs,
                tool=tool_name,
                attempts=self.retry.max_attempts if exc.retryable else 1,
            )

    @staticmethod
    def _key(spec: ToolSpec, args: BaseModel, call: ToolCall) -> str:
        if call.idempotency_key:
            return f"{spec.name}:{call.idempotency_key}"
        payload = json.dumps(args.model_dump(mode="json"), sort_keys=True)
        digest = hashlib.sha256(f"{call.session}|{spec.name}|{payload}".encode()).hexdigest()
        return f"{spec.name}:{digest[:16]}"

    # ----------------------------------------------------------------- export
    def openai_tools(self) -> list[dict[str, Any]]:
        return [s.openai() for s in self.specs]

    def mcp_tools(self) -> list[dict[str, Any]]:
        return [s.mcp() for s in self.specs]

    def langchain_tools(
        self, scopes: Iterable[Scope] = (Scope.READ,), session: str = "lc"
    ) -> list[StructuredTool]:
        """LangChain tools that route through the registry (usable in LangGraph ToolNode)."""
        granted = frozenset(scopes)

        def make(spec: ToolSpec) -> StructuredTool:
            def run(**kwargs: Any) -> str:
                r = self.execute(ToolCall(spec.name, kwargs, granted, session=session))
                return json.dumps(r.output, default=str) if r.ok else str(r.error)

            return StructuredTool.from_function(
                run, name=spec.name, description=spec.description, args_schema=spec.input_model
            )

        return [make(s) for s in self.specs]
