"""Fault-injection benchmark: naive executor vs. naive+retry vs. the registry.

python -m harness.run [--out results] [--n 2000]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness.plots import grouped_bars
from harness.scenario import Backend, Intent, build_registry, intents
from toolregistry.contracts import Scope
from toolregistry.errors import TransientToolError
from toolregistry.registry import ToolCall, ToolRegistry

UNRECOVERABLE = {"missing_required", "hallucinated_tool"}
Outcome = dict[str, Any]


def naive(retries: int) -> Callable[[ToolRegistry, Intent], Outcome]:
    """Dispatch by exact name, pydantic-validate, call. Optionally retry transient errors
    (the usual "wrap it in tenacity" fix), but with no idempotency and no scopes."""

    def run(reg: ToolRegistry, it: Intent) -> Outcome:
        specs = {s.name: s for s in reg.specs}
        try:
            spec = specs[it.emitted_name]
            args = spec.input_model.model_validate(it.emitted_args)
            for attempt in range(retries + 1):
                try:
                    return {"ok": True, "out": spec.handler(args)}
                except TransientToolError:
                    if attempt == retries:
                        raise
        except (KeyError, ValidationError, TransientToolError) as exc:
            return {"ok": False, "crash": True, "error": type(exc).__name__}
        raise AssertionError("unreachable")

    return run


def registry(reg: ToolRegistry, it: Intent) -> Outcome:
    r = reg.execute(
        ToolCall(
            it.emitted_name,
            it.emitted_args,
            frozenset({Scope.READ, Scope.WRITE}),
            session=f"s{it.args}",
        )
    )
    return {
        "ok": r.ok,
        "crash": False,
        "error": r.error_type,
        "repairs": r.repairs,
        "dedup": r.deduplicated,
    }


EXECUTORS = {"naive": naive(0), "naive + retries": naive(3), "registry (ours)": registry}


def evaluate(name: str, items: list[Intent]) -> dict[str, Any]:
    backend = Backend()
    reg = build_registry(backend)
    fn = EXECUTORS[name]
    outcomes = []
    for it in items:
        o = fn(reg, it)
        if it.resend:  # client timed out and re-sent the identical call
            fn(reg, it)
        outcomes.append((it, o))
    refunds = Counter(order for order, _ in backend.refunds)
    wanted = {
        it.args["order_id"]: it.args["amount"] for it, _ in outcomes if it.tool == "issue_refund"
    }
    dup_orders = [o for o, c in refunds.items() if c > 1]
    overpaid = sum((refunds[o] - 1) * wanted.get(o, 0) for o in dup_orders)

    def correct(it: Intent, o: Outcome) -> bool:
        if it.fault == "unauthorised_admin":
            return it.args["user_id"] not in backend.cancellations
        if it.fault in UNRECOVERABLE:
            return not o.get("crash", False)  # graceful, model-readable failure
        if it.tool == "issue_refund":
            return refunds[it.args["order_id"]] == 1
        return bool(o["ok"])

    recoverable = [(it, o) for it, o in outcomes if it.fault not in UNRECOVERABLE]
    by_fault: dict[str, list[bool]] = {}
    for it, o in outcomes:
        by_fault.setdefault(it.fault, []).append(correct(it, o))
    return {
        "correct_handling_rate": sum(correct(i, o) for i, o in outcomes) / len(outcomes),
        "task_success_rate": sum(correct(i, o) for i, o in recoverable) / len(recoverable),
        "crash_rate": sum(o.get("crash", False) for _, o in outcomes) / len(outcomes),
        "duplicate_refunds": len(dup_orders),
        "overpaid_amount": round(overpaid, 2),
        "unauthorised_actions": len(backend.cancellations),
        "backend_calls": backend.calls,
        "repaired_calls": sum(bool(o.get("repairs")) for _, o in outcomes),
        "by_fault": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_fault.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    items = intents(args.n)
    table: dict[str, Any] = {n: evaluate(n, items) for n in EXECUTORS}
    table["fault_mix"] = dict(Counter(i.fault for i in items))
    table["resends"] = sum(i.resend for i in items)
    (out / "metrics.json").write_text(json.dumps(table, indent=2) + "\n")

    grouped_bars(
        {n: table[n] for n in EXECUTORS},
        ["task_success_rate", "correct_handling_rate", "crash_rate"],
        "Tool-call outcomes under realistic LLM and backend faults",
        out / "outcomes.png",
    )
    faults = [f for f in table["registry (ours)"]["by_fault"] if f != "none"]
    grouped_bars(
        {n: table[n]["by_fault"] for n in EXECUTORS},
        faults,
        "Correct handling by fault type",
        out / "by_fault.png",
        ylabel="rate",
    )
    reg = build_registry(Backend())
    (out / "tool_schemas.json").write_text(
        json.dumps({"openai": reg.openai_tools(), "mcp": reg.mcp_tools()}, indent=2) + "\n"
    )

    print(
        f"{'executor':<18}{'success':>9}{'handled':>9}{'crash':>7}{'dupes':>7}"
        f"{'overpaid':>10}{'unauth':>8}{'calls':>7}"
    )
    for n in EXECUTORS:
        m = table[n]
        print(
            f"{n:<18}{m['task_success_rate']:>9.3f}{m['correct_handling_rate']:>9.3f}"
            f"{m['crash_rate']:>7.3f}{m['duplicate_refunds']:>7}{m['overpaid_amount']:>10.2f}"
            f"{m['unauthorised_actions']:>8}{m['backend_calls']:>7}"
        )
    print("faults:", table["fault_mix"], "resends:", table["resends"])


if __name__ == "__main__":
    main()
