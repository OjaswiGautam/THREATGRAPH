import hashlib


def compute_stable_case_key(earliest_event_id: str, entity_ids: list[str]) -> str:
    """Stable case identity (ADR-002): earliest alert + sorted unique entity IDs."""
    payload = "|".join([earliest_event_id, *sorted(set(entity_ids))])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
