"""The call log: every model call, verbatim — the one designated store of case content.

The provider writes each HTTP request ahead: the request entry is stored before anything is
sent, the outcome entry when the call has ended, failed ones included. If the request entry
cannot be stored nothing is sent; if the outcome cannot, the answer is not returned
(.ai/rules/persistence.md).
"""

from hugin.calllog.jsonl import JsonlCallLog
from hugin.calllog.record import (
    Body,
    CallLog,
    CallLogError,
    CallRecord,
    CallStatus,
    Operation,
    OutcomeEntry,
    RequestEntry,
    pair_entries,
)

__all__ = [
    "Body",
    "CallLog",
    "CallLogError",
    "CallRecord",
    "CallStatus",
    "JsonlCallLog",
    "Operation",
    "OutcomeEntry",
    "RequestEntry",
    "pair_entries",
]
