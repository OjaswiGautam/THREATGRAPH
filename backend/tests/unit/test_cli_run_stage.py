from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    script = cwd / "scripts" / "run_stage.py"
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_end_to_end_ingest_entity_label_join(tmp_path: Path):
    backend_dir = Path(__file__).resolve().parents[2]
    auth_file = tmp_path / "auth.txt"
    auth_file.write_text(
        "10,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success\n"
        "20,ANONYMOUS LOGON,?,C3,C4$,NTLM,Network,LogOn,Fail\n",
        encoding="utf-8",
    )
    labels_file = tmp_path / "redteam.txt"
    labels_file.write_text("10,U1@DOM1,C1,C2\n", encoding="utf-8")

    events_dir = tmp_path / "events"
    quarantine_dir = tmp_path / "quarantine"
    resolved_dir = tmp_path / "events_resolved"
    report_path = tmp_path / "report.json"

    r_ingest = _run_cli(
        [
            "ingest",
            "--input",
            str(auth_file),
            "--output-dir",
            str(events_dir),
            "--quarantine-dir",
            str(quarantine_dir),
            "--run-id",
            "cli-run-1",
        ],
        backend_dir,
    )
    assert r_ingest.returncode == 0, r_ingest.stderr
    assert json.loads(r_ingest.stdout)["valid_rows"] == 2
    # Verify structured JSON logs on stderr
    log_lines = [json.loads(line) for line in r_ingest.stderr.strip().splitlines()]
    assert any(entry["stage"] == "ingest" and entry["run_id"] == "cli-run-1" for entry in log_lines)

    r_entity = _run_cli(
        [
            "entity",
            "--input-dir",
            str(events_dir),
            "--output-dir",
            str(resolved_dir),
            "--run-id",
            "cli-run-2",
        ],
        backend_dir,
    )
    assert r_entity.returncode == 0, r_entity.stderr
    assert json.loads(r_entity.stdout)["events_processed"] == 2

    r_eval = _run_cli(
        [
            "label-join",
            "--events-dir",
            str(events_dir),
            "--labels",
            str(labels_file),
            "--report-path",
            str(report_path),
            "--run-id",
            "cli-run-3",
        ],
        backend_dir,
    )
    assert r_eval.returncode == 0, r_eval.stderr
    eval_out = json.loads(r_eval.stdout)
    assert eval_out["matched_records"] == 1
    assert eval_out["match_rate"] == 1.0


def test_cli_failures_return_nonzero_exit_codes(tmp_path: Path):
    backend_dir = Path(__file__).resolve().parents[2]

    # Missing input file -> exit code 1
    r_missing = _run_cli(
        [
            "ingest",
            "--input",
            str(tmp_path / "does_not_exist.txt"),
            "--output-dir",
            str(tmp_path / "ev"),
            "--quarantine-dir",
            str(tmp_path / "q"),
        ],
        backend_dir,
    )
    assert r_missing.returncode == 1
    err_log = json.loads(r_missing.stderr.strip().splitlines()[-1])
    assert err_log["level"] == "ERROR"
    assert err_log["error_code"] == "INPUT_INTEGRITY"

    # Invalid configuration -> exit code 2
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("dataset: not_a_dict\n", encoding="utf-8")
    r_cfg = _run_cli(
        ["ingest", "--config", str(bad_cfg)],
        backend_dir,
    )
    assert r_cfg.returncode == 2
