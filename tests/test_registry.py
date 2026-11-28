from typing import Any

import pytest
from pydantic import BaseModel

from harness.scenario import Backend, build_registry
from toolregistry.contracts import Scope, ToolSpec
from toolregistry.errors import (
    CircuitOpenError,
    InvalidArgumentsError,
    TransientToolError,
    UnknownToolError,
)
from toolregistry.registry import ToolCall, ToolRegistry
from toolregistry.repair import repair, resolve_name
from toolregistry.resilience import CircuitBreaker, RetryPolicy

RW = frozenset({Scope.READ, Scope.WRITE})


def test_repairs_common_llm_mistakes() -> None:
    reg = build_registry(Backend(p_transient=0))
    r = reg.execute(
        ToolCall(
            "issueRefund",
            {"orderId": "42", "amount": "10.5", "reason": "DAMAGED", "confidence": 0.9},
            RW,
        )
    )
    assert r.ok, r.error
    assert any("orderId" in n for n in r.repairs) and any("DAMAGED" in n for n in r.repairs)
    assert any("confidence" in n for n in r.repairs)


def test_unknown_tool_and_invalid_args_are_model_readable() -> None:
    reg = build_registry(Backend(p_transient=0))
    bad = reg.execute(ToolCall("delete_everything", {}))
    assert not bad.ok and bad.error_type == "UnknownToolError" and "available" in (bad.error or "")
    miss = reg.execute(ToolCall("lookup_order", {}))
    assert miss.error_type == "InvalidArgumentsError" and "order_id" in (miss.error or "")


def test_scopes_and_approval() -> None:
    reg = build_registry(Backend(p_transient=0))
    assert (
        reg.execute(
            ToolCall("issue_refund", {"order_id": 1, "amount": 5, "reason": "late"})
        ).error_type
        == "PermissionDeniedError"
    )
    admin = frozenset({Scope.ADMIN})
    assert (
        reg.execute(ToolCall("cancel_subscription", {"user_id": 3}, admin)).error_type
        == "ApprovalRequiredError"
    )
    ok = reg.execute(
        ToolCall(
            "cancel_subscription", {"user_id": 3}, admin, approval_token="approved-by-supervisor"
        )
    )
    assert ok.ok


def test_commit_then_timeout_never_double_charges() -> None:
    backend = Backend(p_transient=1.0, p_commit_then_timeout=1.0)
    reg = build_registry(backend)
    r = reg.execute(ToolCall("issue_refund", {"order_id": 9, "amount": 20, "reason": "late"}, RW))
    assert r.ok and r.attempts == 2  # first attempt committed then timed out
    again = reg.execute(
        ToolCall("issue_refund", {"order_id": 9, "amount": 20, "reason": "late"}, RW)
    )
    assert again.deduplicated and len(backend.refunds) == 1


def test_explicit_idempotency_key_and_audit() -> None:
    backend = Backend(p_transient=0)
    reg = build_registry(backend)
    for amt in (5, 6):  # different args, same caller-supplied key -> one refund
        reg.execute(
            ToolCall(
                "issue_refund",
                {"order_id": 1, "amount": amt, "reason": "late"},
                RW,
                idempotency_key="ticket-77",
            )
        )
    assert len(backend.refunds) == 1 and len(reg.audit) == 2


def test_retry_exhaustion_and_circuit_breaker() -> None:
    calls: list[int] = []

    class In(BaseModel):
        x: int

    def flaky(a: Any) -> int:
        calls.append(1)
        raise TransientToolError("down")

    reg = ToolRegistry(retry=RetryPolicy(max_attempts=3, sleep=lambda s: None, seed=0))
    reg.register(ToolSpec("flaky", "always fails", In, flaky))
    r = reg.execute(ToolCall("flaky", {"x": 1}))
    assert not r.ok and r.error_type == "TransientToolError" and len(calls) == 3
    reg.execute(ToolCall("flaky", {"x": 1}))
    assert reg.breaker("flaky").trips == 1
    cb = CircuitBreaker(threshold=1, cooldown=1)
    cb.failure()
    with pytest.raises(CircuitOpenError):
        cb.guard()
    cb.guard()  # half-open again


def test_registration_and_exports() -> None:
    reg = build_registry(Backend())
    with pytest.raises(ValueError):
        reg.register(reg.specs[0])

    class Ping(BaseModel):
        n: int

    @reg.tool(input_model=Ping)
    def ping(a: Ping) -> int:
        """Echo."""
        return a.n

    assert reg.execute(ToolCall("ping", {"n": "4"})).output == 4
    assert {t["function"]["name"] for t in reg.openai_tools()} >= {"ping", "issue_refund"}
    mcp = {t["name"]: t for t in reg.mcp_tools()}
    assert mcp["issue_refund"]["annotations"]["readOnlyHint"] is False
    lc = {t.name: t for t in reg.langchain_tools(scopes=(Scope.READ,))}
    assert '"status": "delivered"' in lc["lookup_order"].invoke({"order_id": 5})
    assert "PermissionDeniedError" in lc["issue_refund"].invoke(
        {"order_id": 5, "amount": 1, "reason": "late"}
    )


def test_repair_helpers() -> None:
    assert resolve_name("lookupOrder", ["lookup_order"]) == "lookup_order"
    assert resolve_name("lookup_ordr", ["lookup_order"]) == "lookup_order"
    with pytest.raises(UnknownToolError):
        resolve_name("rm_rf", ["lookup_order"])

    class M(BaseModel):
        n: int

    with pytest.raises(InvalidArgumentsError):
        repair(M, {"n": "not a number"})
    assert RetryPolicy(seed=0).delay(10) <= 1.0
