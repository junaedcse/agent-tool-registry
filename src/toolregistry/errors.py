"""Typed error taxonomy. Every failure an agent can see maps to one of these, with a
message written *for the model*: what went wrong and how to call the tool correctly."""

from __future__ import annotations


class ToolError(Exception):
    retryable = False

    def for_model(self) -> str:
        return f"{type(self).__name__}: {self}"


class UnknownToolError(ToolError):
    pass


class InvalidArgumentsError(ToolError):
    pass


class PermissionDeniedError(ToolError):
    pass


class ApprovalRequiredError(ToolError):
    pass


class TransientToolError(ToolError):
    """Timeouts, 5xx, throttling: safe to retry."""

    retryable = True


class CircuitOpenError(ToolError):
    retryable = True
