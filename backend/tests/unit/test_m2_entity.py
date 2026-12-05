from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from treatgraph.contracts.config import load_config
from treatgraph.contracts.enums import EntityType
from treatgraph.entity.resolver import (
    IdentityCategory,
    classify_and_resolve,
    normalize_identity,
    resolve_entity_id,
    resolve_events_parquet,
)
from treatgraph.ingest.lanl_auth import ingest_lanl_auth


def test_uuidv5_stability_and_dataset_isolation():
    id1 = resolve_entity_id("U123@DOM1", dataset="lanl_cyber1", default_type=EntityType.USER)
    id2 = resolve_entity_id("U123@DOM1", dataset="lanl_cyber1", default_type=EntityType.USER)
    id_other_ds = resolve_entity_id("U123@DOM1", dataset="other_ds", default_type=EntityType.USER)
    assert id1 is not None
    assert id1 == id2
    assert id1 != id_other_ds


def test_distinct_entity_types_produce_distinct_ids():
    user_id = resolve_entity_id("C123", dataset="lanl_cyber1", default_type=EntityType.USER)
    host_id = resolve_entity_id("C123", dataset="lanl_cyber1", default_type=EntityType.HOST)
    assert user_id != host_id


def test_machine_account_handling():
    res = classify_and_resolve("C123$", dataset="lanl_cyber1", default_type=EntityType.USER)
    assert res is not None
    assert res.entity_type == EntityType.HOST
    assert res.category == IdentityCategory.MACHINE_ACCOUNT
    assert res.canonical_key == "c123$"

    human = classify_and_resolve("C123", dataset="lanl_cyber1", default_type=EntityType.USER)
    assert human is not None
    assert human.entity_type == EntityType.USER
    assert res.entity_id != human.entity_id


def test_anonymous_logon_handling():
    anon1 = classify_and_resolve("ANONYMOUS LOGON", dataset="lanl_cyber1", default_type=EntityType.USER)
    anon2 = classify_and_resolve("  anonymous   logon ", dataset="lanl_cyber1", default_type=EntityType.USER)
    assert anon1 is not None and anon2 is not None
    assert anon1.category == IdentityCategory.ANONYMOUS_LOGON
    assert anon1.entity_id == anon2.entity_id

    regular = classify_and_resolve("anonymous_logon", dataset="lanl_cyber1", default_type=EntityType.USER)
    assert regular is not None
    assert anon1.entity_id != regular.entity_id


def test_service_account_classification_not_overbroad():
    svc = classify_and_resolve("SVC_BACKUP@DOM1", dataset="lanl_cyber1", default_type=EntityType.USER)
    local_svc = classify_and_resolve("LOCAL SERVICE", dataset="lanl_cyber1", default_type=EntityType.USER)
    normal_dash = classify_and_resolve("alice-smith@DOM1", dataset="lanl_cyber1", default_type=EntityType.USER)
    assert svc is not None and svc.category == IdentityCategory.SERVICE_ACCOUNT
    assert local_svc is not None and local_svc.category == IdentityCategory.SERVICE_ACCOUNT
    assert normal_dash is not None and normal_dash.category == IdentityCategory.USER


def test_domain_case_and_idempotent_normalization():
    variants = [
        "U123@DOM1",
        "  u123@dom1. ",
        "DOM1\\U123",
        "dom1\\u123",
    ]
    resolved_ids = {
        resolve_entity_id(v, dataset="lanl_cyber1", default_type=EntityType.USER)
        for v in variants
    }
    assert len(resolved_ids) == 1

    for sample in [*variants, "ANONYMOUS LOGON@DOM1.", "C123$", "  C99.DOM1.  "]:
        once = normalize_identity(sample)
        twice = normalize_identity(once)
        assert once == twice


def test_null_identity_handling():
    assert resolve_entity_id(None, dataset="lanl_cyber1", default_type=EntityType.USER) is None
    assert resolve_entity_id("   ", dataset="lanl_cyber1", default_type=EntityType.USER) is None


def test_distinct_identities_do_not_collapse():
    pairs = [
        ("U1@DOM1", "U1@DOM2", EntityType.USER),
        ("U1@DOM1", "U2@DOM1", EntityType.USER),
        ("C123", "C123$", EntityType.HOST),
        ("ANONYMOUS LOGON", "anonymous_logon", EntityType.USER),
    ]
    for left, right, etype in pairs:
        assert resolve_entity_id(left, dataset="lanl_cyber1", default_type=etype) != resolve_entity_id(
            right, dataset="lanl_cyber1", default_type=etype
        )


def test_batch_order_independence_and_repeated_consistency(tmp_path: Path):
    cfg = load_config()
    auth1 = tmp_path / "auth1.txt"
    auth2 = tmp_path / "auth2.txt"
    r1 = "1,U1@DOM1,U2@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
    r2 = "2,U1@DOM1,ANONYMOUS LOGON,C1,C3$,NTLM,Network,LogOn,Fail\n"
    auth1.write_text(r1 + r2, encoding="utf-8")
    auth2.write_text(r2 + r1, encoding="utf-8")

    ingest_lanl_auth(
        auth_path=auth1,
        events_output_dir=tmp_path / "ev1",
        quarantine_output_dir=tmp_path / "q1",
        config=cfg,
        run_id="r1",
    )
    ingest_lanl_auth(
        auth_path=auth2,
        events_output_dir=tmp_path / "ev2",
        quarantine_output_dir=tmp_path / "q2",
        config=cfg,
        run_id="r2",
    )

    resolve_events_parquet(
        events_input_dir=tmp_path / "ev1",
        events_output_dir=tmp_path / "res1",
        config=cfg,
        run_id="ent1",
        batch_size=1,
    )
    resolve_events_parquet(
        events_input_dir=tmp_path / "ev2",
        events_output_dir=tmp_path / "res2",
        config=cfg,
        run_id="ent2",
        batch_size=10,
    )

    t1 = pq.ParquetFile(next((tmp_path / "res1").rglob("*.parquet"))).read().to_pydict()
    t2 = pq.ParquetFile(next((tmp_path / "res2").rglob("*.parquet"))).read().to_pydict()
    assert t1["user_id"][0] == t1["user_id"][1]
    assert set(t1["dst_host_id"]) == set(t2["dst_host_id"])
    assert set(t1["user_id"]) == set(t2["user_id"])
