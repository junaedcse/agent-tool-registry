<div align="center">

# Agent Tool Registry

**Production-grade tool calling for LLM agents: typed contracts, argument repair, retries, circuit breakers, idempotency and permission scopes**

[![CI](https://github.com/junaedcse/agent-tool-registry/actions/workflows/ci.yml/badge.svg)](https://github.com/junaedcse/agent-tool-registry/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2%20contracts-E92063?logo=pydantic&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-StructuredTool%20export-1C3C3C?logo=langchain&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-schema%20export-7C3AED)
![Coverage](https://img.shields.io/badge/coverage-99%25-22C55E)
![mypy](https://img.shields.io/badge/mypy-strict-2A6DB2)
![License](https://img.shields.io/badge/license-MIT-64748B)

</div>

---

> [!IMPORTANT]
> **What this achieves.** 2,000 customer-support tool calls were replayed with realistic faults: malformed LLM arguments, misspelled and hallucinated tool names, unauthorised admin actions, 8% backend timeouts (some of which *commit before timing out*) and 7% client resends. Calling tools directly crashed the agent loop on **21%** of calls, issued **37 duplicate refunds ($5,570 overpaid)** and executed **43 unauthorised cancellations**. Adding retries alone made the money loss **worse: 53 duplicates, $8,291**. Routing the same calls through the registry produced **0 crashes, 0 duplicate charges and 0 unauthorised actions**.

## Results

| Executor | Task success ↑ | Correct handling ↑ | Agent-loop crashes ↓ | Duplicate refunds ↓ | Overpaid ↓ | Unauthorised actions ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Direct call (`tools[name](**args)`) | 0.799 | 0.762 | 20.8% | 37 | $5,570 | 43 |
| Direct call + retries | 0.848 | 0.808 | 14.4% | 53 | **$8,291** | 45 |
| **Tool registry** | **1.000** | **1.000** | **0%** | **0** | **$0** | **0** |

<p align="center"><img src="results/outcomes.png" width="85%" alt="Outcomes"/></p>

<details>
<summary><b>Correct handling by fault type</b></summary>

| Fault (share of calls) | Direct | Direct + retries | Registry | How the registry handles it |
|---|:---:|:---:|:---:|---|
| Numeric string `"42"` (10%) | 0.91 | 0.96 | **1.00** | Pydantic lax coercion |
| Enum case `"DAMAGED"` (3%) | 0.00 | 0.00 | **1.00** | Case-insensitive enum normalisation |
| camelCase key `orderId` (4%) | 0.00 | 0.00 | **1.00** | Key normalisation |
| Extra field (3%) | 0.90 | 1.00 | **1.00** | Dropped, with a repair note |
| Tool-name typo (3%) | 0.00 | 0.00 | **1.00** | Fuzzy resolve (cutoff 0.85) |
| Missing required arg (4%) | 0.00 | 0.00 | **1.00**\* | Model-readable error with the expected schema |
| Hallucinated tool (1%) | 0.00 | 0.00 | **1.00**\* | `UnknownToolError` listing the available tools |
| Unauthorised admin call (2%) | 0.02 | 0.00 | **1.00** | Scope check + human-approval token |

<sub>\* Unrecoverable faults count as correctly handled when the agent gets a model-readable error instead of a crash, so it can ask the user or re-plan.</sub>

<img src="results/by_fault.png" width="90%" alt="By fault"/>
</details>

> [!NOTE]
> The registry scores 1.000 because every fault class in this benchmark is one it is designed to handle; the benchmark verifies those mechanisms, it does not claim perfection on unseen faults. The main finding is in the baselines: **retries without idempotency increase financial loss by 49%**, because writes that committed and then timed out get replayed.

## The failure that costs money

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent
    participant R as Registry
    participant S as Refund service
    A->>R: issue_refund(order 1042, $80)
    R->>S: POST /refunds  (Idempotency-Key: k1)
    S-->>S: refund committed ✅
    S--xR: 504 timeout
    Note over R: retryable error → backoff + jitter
    R->>S: POST /refunds  (Idempotency-Key: k1)
    S-->>R: 200 (replayed result, no second refund)
    R-->>A: ok, attempts=2
    A->>R: same call re-sent by client
    R-->>A: ok, deduplicated=true (no backend call)
```

## Architecture

```mermaid
flowchart LR
    C([LLM tool call]):::input --> N[Resolve name<br/>exact · snake_case · fuzzy]:::step
    N --> P{Scope &<br/>approval}:::gate
    P -- denied --> E([Model-readable error]):::err
    P --> V[Repair & validate<br/>Pydantic contract]:::step
    V -- invalid --> E
    V --> I{Idempotency<br/>cache}:::gate
    I -- hit --> O([Cached result]):::ok
    I -- miss --> B{Circuit<br/>breaker}:::gate
    B -- open --> E
    B --> X[Retry with backoff + jitter<br/>key propagated to backend]:::step
    X --> O
    X -- exhausted --> E
    O & E --> L[(Audit log)]:::store

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef step fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef gate fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef err fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    classDef ok fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef store fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
```

## Quickstart

```bash
git clone https://github.com/junaedcse/agent-tool-registry.git
cd agent-tool-registry
python -m venv .venv && source .venv/bin/activate
make install
make all              # lint → mypy --strict → tests → fault-injection benchmark
```

**Define tools once, with contracts**

```python
from pydantic import BaseModel, Field
from toolregistry.contracts import Scope
from toolregistry.registry import ToolCall, ToolRegistry

reg = ToolRegistry()

class RefundIn(BaseModel):
    order_id: int = Field(gt=0)
    amount: float = Field(gt=0, le=5000)

@reg.tool(input_model=RefundIn, scope=Scope.WRITE, side_effects=True)
def issue_refund(args: RefundIn) -> dict:
    """Refund an order (money moves)."""
    return payments.refund(args.order_id, args.amount)   # reads IDEMPOTENCY_KEY for its header

result = reg.execute(ToolCall("issueRefund", {"orderId": "1042", "amount": 80},
                              scopes=frozenset({Scope.READ, Scope.WRITE})))
result.ok, result.repairs, result.attempts
# (True, ["resolved tool 'issueRefund' -> 'issue_refund'", "renamed 'orderId' -> 'order_id'"], 1)
```

**Export the same contracts everywhere**

```python
reg.openai_tools()                 # OpenAI / Anthropic-style function schemas
reg.mcp_tools()                    # MCP tool definitions with read-only / destructive hints
reg.langchain_tools(scopes=[Scope.READ])   # StructuredTools for LangGraph's ToolNode
```

Example schemas: [`results/tool_schemas.json`](results/tool_schemas.json).

## Design decisions

| Decision | Why |
|---|---|
| Errors are **returned**, never raised to the agent loop | One malformed call should cost one model turn, not the whole session |
| Only **lossless** repairs | Casing, key style and numeric strings are safe; guessing a missing amount is not |
| Idempotency key **propagated to the backend** | The registry cache alone cannot stop a duplicate when the write committed and the response was lost |
| Derived keys = hash(session, tool, canonical args) | Client resends dedupe automatically; callers can still pass explicit keys (e.g. a ticket ID) |
| Scopes per tool + approval tokens for destructive actions | Least privilege for agents; the human-in-the-loop requirement is enforced in code, not in the prompt |
| Full-jitter exponential backoff + circuit breaker | Avoids synchronised retry storms and stops hammering a dead dependency |

## Project layout

```text
src/toolregistry/
├── contracts.py    # ToolSpec: schema, scope, side effects, approval, version; OpenAI/MCP export
├── repair.py       # name resolution + lossless argument repair
├── resilience.py   # RetryPolicy (full jitter) + CircuitBreaker
├── registry.py     # execution pipeline, idempotency, audit, LangChain export
└── errors.py       # typed, model-readable error taxonomy
harness/            # support-desk tools, fault-injecting backend, LLM call simulator
```

## Quality gates

```text
ruff ✔   mypy --strict ✔   pytest ✔ 8 passed (99% coverage)   benchmark ✔ runs in CI
```

## Limitations & next steps

- [ ] Persistent idempotency store (Redis with TTL) for multi-process deployments
- [ ] Per-tool rate limits and cost budgets per session
- [ ] Async execution path and parallel tool calls
- [ ] OpenTelemetry spans per tool call (see `ai-observability-stack`)

## License

MIT © Md Junaedur Rahman
