from enum import StrEnum


class Role(StrEnum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


class CaseStatus(StrEnum):
    NEW = "new"
    IN_REVIEW = "in_review"
    CLOSED = "closed"


class VerdictLabel(StrEnum):
    TRUE_POSITIVE = "true_positive"
    FALSE_POSITIVE = "false_positive"
    BENIGN_NOTABLE = "benign_notable"
    NEEDS_CONTEXT = "needs_context"


class Behaviour(StrEnum):
    LATERAL_MOVEMENT = "lateral_movement"
    UNKNOWN = "unknown"


class RunKind(StrEnum):
    INGEST = "ingest"
    TRAIN = "train"
    SCORE = "score"
    CORRELATE = "correlate"
    EVALUATE = "evaluate"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EntityType(StrEnum):
    USER = "user"
    HOST = "host"
    PROCESS = "process"


class Relation(StrEnum):
    AUTHENTICATED_TO = "authenticated_to"
    CONNECTED_TO = "connected_to"
    RESOLVED = "resolved"
    EXECUTED = "executed"
