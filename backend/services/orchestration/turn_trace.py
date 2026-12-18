"""Per-turn debug trace.

Every stage of a chat turn (router, each executor, retrieval, CRAG, synthesis) adds one entry with
a status of ok, warn or error. All entries are kept, so a turn that fails in two places shows both.
When settings.DEBUG_TRACE is on, chat_service sends the trace to the UI as one `turn_debug` event.
"""
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional


class TraceStatus(str, Enum):
    OK = "ok"
    WARN = "warn"
    ERROR = "error"


class FailureReason(str, Enum):
    """Why a turn (or one part of it) produced no answer. Each has its own user-facing message."""
    PROMPT_TOO_LONG = "PROMPT_TOO_LONG"
    REFUSED = "REFUSED"
    ACCESS_DENIED = "ACCESS_DENIED"
    NO_MATCH = "NO_MATCH"
    RETRIEVAL_DOWN = "RETRIEVAL_DOWN"
    ROUTER_DOWN = "ROUTER_DOWN"
    ROUTER_BAD_REPLY = "ROUTER_BAD_REPLY"
    MODEL_RATE_LIMITED = "MODEL_RATE_LIMITED"
    TOOL_ERROR = "TOOL_ERROR"
    STREAM_FAILED = "STREAM_FAILED"


@dataclass
class TraceEntry:
    stage: str
    status: TraceStatus
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    reason: Optional[FailureReason] = None
    at_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "stage": self.stage,
            "status": self.status.value,
            "message": self.message,
            "at_ms": self.at_ms,
        }
        if self.details:
            out["details"] = self.details
        if self.reason is not None:
            # A plain string slipped in as reason must not break the whole stream's last frames.
            out["reason"] = getattr(self.reason, "value", str(self.reason))
        return out


class TurnTrace:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.entries: List[TraceEntry] = []

    def _add(
        self,
        stage: str,
        status: TraceStatus,
        message: str,
        reason: Optional[FailureReason] = None,
        **details: Any,
    ) -> None:
        self.entries.append(
            TraceEntry(
                stage=stage,
                status=status,
                message=message,
                details={k: v for k, v in details.items() if v is not None},
                reason=reason,
                at_ms=round((time.perf_counter() - self._t0) * 1000.0, 1),
            )
        )

    def ok(self, stage: str, message: str, **details: Any) -> None:
        self._add(stage, TraceStatus.OK, message, **details)

    def warn(self, stage: str, message: str, reason: Optional[FailureReason] = None, **details: Any) -> None:
        self._add(stage, TraceStatus.WARN, message, reason=reason, **details)

    def error(self, stage: str, message: str, reason: Optional[FailureReason] = None, **details: Any) -> None:
        self._add(stage, TraceStatus.ERROR, message, reason=reason, **details)

    @property
    def reasons(self) -> List[FailureReason]:
        return [e.reason for e in self.entries if e.reason is not None]

    def to_payload(self) -> Dict[str, Any]:
        return {
            "total_ms": round((time.perf_counter() - self._t0) * 1000.0, 1),
            "errors": sum(1 for e in self.entries if e.status == TraceStatus.ERROR),
            "warnings": sum(1 for e in self.entries if e.status == TraceStatus.WARN),
            "entries": [e.to_dict() for e in self.entries],
        }
