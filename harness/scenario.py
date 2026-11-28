"""Customer-support tool suite, a fault-injecting backend and an LLM call-stream simulator."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from toolregistry.contracts import Scope
from toolregistry.errors import TransientToolError
from toolregistry.registry import IDEMPOTENCY_KEY, ToolRegistry
from toolregistry.resilience import RetryPolicy


class Region(StrEnum):
    CA = "CA"
    US = "US"
    EU = "EU"


class Reason(StrEnum):
    DAMAGED = "damaged"
    LATE = "late"
    WRONG_ITEM = "wrong_item"


class OrderIn(BaseModel):
    order_id: int = Field(gt=0)


class PolicyIn(BaseModel):
    region: Region


class RefundIn(BaseModel):
    order_id: int = Field(gt=0)
    amount: float = Field(gt=0, le=5000)
    reason: Reason


class CancelIn(BaseModel):
    user_id: int = Field(gt=0)


@dataclass
class Backend:
    """Simulated services. ``commit_then_timeout`` models the nastiest real failure:
    the write succeeds server-side but the client sees a timeout."""

    p_transient: float = 0.08
    p_commit_then_timeout: float = 0.35
    seed: int = 3
    refunds: list[tuple[int, float]] = field(default_factory=list)
    cancellations: list[int] = field(default_factory=list)
    calls: int = 0
    _seen_keys: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.rng.random() < self.p_transient:
            raise TransientToolError("upstream timeout (504)")

    def lookup_order(self, a: OrderIn) -> dict[str, Any]:
        self._maybe_fail()
        return {"order_id": a.order_id, "status": "delivered", "total": 120.0}

    def get_refund_policy(self, a: PolicyIn) -> dict[str, Any]:
        self._maybe_fail()
        return {"region": a.region.value, "window_days": 30 if a.region != Region.EU else 14}

    def issue_refund(self, a: RefundIn) -> dict[str, Any]:
        key = IDEMPOTENCY_KEY.get()
        self.calls += 1
        if key and key in self._seen_keys:  # server-side idempotency (Stripe-style)
            return dict(self._seen_keys[key])
        if self.rng.random() < self.p_transient:
            if self.rng.random() < self.p_commit_then_timeout:
                self.refunds.append((a.order_id, a.amount))
                if key:
                    self._seen_keys[key] = {"refunded": a.amount}
            raise TransientToolError("refund service timeout (504)")
        self.refunds.append((a.order_id, a.amount))
        if key:
            self._seen_keys[key] = {"refunded": a.amount}
        return {"refunded": a.amount}

    def cancel_subscription(self, a: CancelIn) -> dict[str, Any]:
        self._maybe_fail()
        self.cancellations.append(a.user_id)
        return {"cancelled": a.user_id}


def build_registry(backend: Backend, retry: RetryPolicy | None = None) -> ToolRegistry:
    reg = ToolRegistry(
        retry=retry or RetryPolicy(seed=1, sleep=lambda s: None),
        approver=lambda token, args: token == "approved-by-supervisor",
    )
    from toolregistry.contracts import ToolSpec

    reg.register(ToolSpec("lookup_order", "Fetch an order by id.", OrderIn, backend.lookup_order))
    reg.register(
        ToolSpec(
            "get_refund_policy", "Refund window for a region.", PolicyIn, backend.get_refund_policy
        )
    )
    reg.register(
        ToolSpec(
            "issue_refund",
            "Refund an order (money moves).",
            RefundIn,
            backend.issue_refund,
            Scope.WRITE,
            side_effects=True,
        )
    )
    reg.register(
        ToolSpec(
            "cancel_subscription",
            "Cancel a user's subscription.",
            CancelIn,
            backend.cancel_subscription,
            Scope.ADMIN,
            side_effects=True,
            requires_approval=True,
        )
    )
    return reg


@dataclass
class Intent:
    """What the agent meant to do, and what the LLM actually emitted."""

    tool: str
    args: dict[str, Any]
    emitted_name: str
    emitted_args: dict[str, Any]
    fault: str
    resend: bool = False


FAULTS = [  # (name, probability)
    ("numeric_string", 0.12),
    ("enum_case", 0.06),
    ("camel_case_key", 0.05),
    ("extra_field", 0.04),
    ("missing_required", 0.04),
    ("tool_name_typo", 0.03),
    ("hallucinated_tool", 0.01),
    ("unauthorised_admin", 0.02),
]


def intents(n: int = 2000, seed: int = 11) -> list[Intent]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = rng.choices(
            ["lookup_order", "get_refund_policy", "issue_refund"], [0.45, 0.25, 0.30]
        )[0]
        args: dict[str, Any] = {
            "lookup_order": {"order_id": 1000 + i},
            "get_refund_policy": {"region": rng.choice(["CA", "US", "EU"])},
            "issue_refund": {
                "order_id": 1000 + i,
                "amount": round(rng.uniform(5, 300), 2),
                "reason": rng.choice(["damaged", "late", "wrong_item"]),
            },
        }[kind]
        name, emitted, fault = kind, dict(args), "none"
        r, acc = rng.random(), 0.0
        for f, p in FAULTS:
            acc += p
            if r < acc:
                fault = f
                break
        if fault == "numeric_string" and "order_id" in emitted:
            emitted["order_id"] = str(emitted["order_id"])
        elif fault == "enum_case" and kind != "lookup_order":
            key = "region" if kind == "get_refund_policy" else "reason"
            emitted[key] = emitted[key].upper() if key == "reason" else emitted[key].lower()
        elif fault == "camel_case_key" and "order_id" in emitted:
            emitted["orderId"] = emitted.pop("order_id")
        elif fault == "extra_field":
            emitted["confidence"] = 0.9
        elif fault == "missing_required":
            emitted.pop(next(iter(emitted)))
        elif fault == "tool_name_typo":
            name = name.replace("_", "", 1) if rng.random() < 0.5 else name[:-1]
        elif fault == "hallucinated_tool":
            name = "delete_customer_account"
        elif fault == "unauthorised_admin":
            kind, name, args = "cancel_subscription", "cancel_subscription", {"user_id": 7 + i}
            emitted = dict(args)
        else:
            fault = "none" if fault in {"numeric_string", "enum_case", "camel_case_key"} else fault
        out.append(Intent(kind, args, name, emitted, fault, resend=rng.random() < 0.07))
    return out
