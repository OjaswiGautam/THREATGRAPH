"""CLI entrypoint for Phases 0-2 offline pipeline execution."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from treatgraph.contracts.atomic import AtomicPublishError
from treatgraph.contracts.config import (
    ConfigError,
    find_repo_root,
    generate_run_id,
    load_config,
)
from treatgraph.contracts.logging import get_logger, log_stage_event
from treatgraph.contracts.schemas import SchemaContractError
from treatgraph.detect.baseline_io import (
    BaselineExecutionError,
    run_rarity_baseline_pipeline,
)
from treatgraph.detect.rarity import RarityConfig, load_rarity_config
from treatgraph.detect.rarity_rolling import RollingRarityConfig, load_rolling_rarity_config
from treatgraph.entity.resolver import EntityResolutionError, resolve_events_parquet
from treatgraph.eval.label_join import LabelJoinError, join_redteam_labels
from treatgraph.ingest.lanl_auth import IngestError, ingest_lanl_auth
from treatgraph.ingest.quarantine import QuarantineThresholdExceededError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_stage.py",
        description="TreatGraph Phase 0 offline CLI pipeline",
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    def _add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", type=Path, default=None, help="Path to YAML config (default: configs/base.yaml)")
        sub.add_argument("--run-id", type=str, default=None, help="Deterministic or custom run ID")
        sub.add_argument("--batch-size", type=int, default=50_000, help="Streaming batch size")

    p_ingest = subparsers.add_parser("ingest", help="Run M1 LANL auth ingestion")
    _add_common(p_ingest)
    p_ingest.add_argument("--input", type=Path, default=None, help="Path to LANL auth.txt")
    p_ingest.add_argument("--output-dir", type=Path, default=None, help="Normalized events output dir")
    p_ingest.add_argument("--quarantine-dir", type=Path, default=None, help="Quarantine output dir")

    p_entity = subparsers.add_parser("entity", help="Run M2 deterministic entity resolution")
    _add_common(p_entity)
    p_entity.add_argument("--input-dir", type=Path, default=None, help="Normalized events input dir")
    p_entity.add_argument("--output-dir", type=Path, default=None, help="Resolved events output dir")

    p_eval = subparsers.add_parser("label-join", help="Run M9 isolated red-team label join")
    _add_common(p_eval)
    p_eval.add_argument("--events-dir", type=Path, default=None, help="Normalized events dir")
    p_eval.add_argument("--labels", type=Path, default=None, help="Optional redteam.txt path override")
    p_eval.add_argument("--report-path", type=Path, default=None, help="Optional JSON report output path")

    p_rarity = subparsers.add_parser("rarity-baseline", help="Run Phase 0/1 rarity baseline (fit/calibrate/score)")
    _add_common(p_rarity)
    p_rarity.add_argument(
        "--detector-mode",
        choices=("expanding", "rolling"),
        default="expanding",
        help="Detector mode: expanding (Phase 0) or rolling (Phase 1)",
    )
    p_rarity.add_argument("--rarity-config", type=Path, default=None, help="Path to rarity YAML config")
    p_rarity.add_argument("--events-dir", type=Path, default=None, help="Normalized events dir")
    p_rarity.add_argument("--output-dir", type=Path, default=None, help="Scores output dir")
    p_rarity.add_argument("--report-dir", type=Path, default=None, help="Daily volume report output dir")
    p_rarity.add_argument("--seed", type=int, default=None, help="Random seed override")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    stage = args.stage
    run_id = args.run_id or generate_run_id()
    logger = get_logger(f"treatgraph.cli.{stage}")

    try:
        repo_root = find_repo_root()
        config = load_config(args.config)
        dataset = config.dataset.name

        if stage == "ingest":
            auth_path = args.input or (repo_root / "data" / "raw" / dataset / "auth.txt")
            events_out = args.output_dir or (repo_root / "data" / "events" / dataset)
            quarantine_out = args.quarantine_dir or (repo_root / "data" / "quarantine" / run_id)
            res = ingest_lanl_auth(
                auth_path=auth_path,
                events_output_dir=events_out,
                quarantine_output_dir=quarantine_out,
                config=config,
                run_id=run_id,
                batch_size=args.batch_size,
                logger=logger,
            )
            summary = {
                "stage": "ingest",
                "run_id": res.run_id,
                "total_rows": res.total_rows,
                "valid_rows": res.valid_rows,
                "rejected_rows": res.rejected_rows,
                "malformed_rate": res.malformed_rate,
                "output_dir": res.output_dir.as_posix(),
                "quarantine_dir": res.quarantine_dir.as_posix(),
            }
            print(json.dumps(summary, indent=2))
            return 0

        if stage == "entity":
            events_in = args.input_dir or (repo_root / "data" / "events" / dataset)
            events_out = args.output_dir or (repo_root / "data" / "events_resolved" / dataset)
            res_ent = resolve_events_parquet(
                events_input_dir=events_in,
                events_output_dir=events_out,
                config=config,
                run_id=run_id,
                batch_size=args.batch_size,
                logger=logger,
            )
            summary = {
                "stage": "entity",
                "run_id": res_ent.run_id,
                "events_processed": res_ent.events_processed,
                "unique_entities_resolved": res_ent.unique_entities_resolved,
                "output_dir": res_ent.output_dir.as_posix(),
            }
            print(json.dumps(summary, indent=2))
            return 0

        if stage == "label-join":
            events_dir = args.events_dir or (repo_root / "data" / "events" / dataset)
            report_path = args.report_path or (
                repo_root / "data" / "eval" / run_id / "label_join_report.json"
            )
            res_eval = join_redteam_labels(
                events_dir=events_dir,
                config=config,
                labels_path=args.labels,
                report_output_path=report_path,
                run_id=run_id,
                batch_size=args.batch_size,
                logger=logger,
            )
            print(res_eval.report.model_dump_json(indent=2))
            return 0

        if stage == "rarity-baseline":
            rarity_cfg: RarityConfig | RollingRarityConfig
            if args.detector_mode == "rolling":
                rarity_cfg = load_rolling_rarity_config(args.rarity_config)
            else:
                rarity_cfg = load_rarity_config(args.rarity_config)
            events_dir = args.events_dir or (repo_root / "data" / "events" / dataset)
            scores_out = args.output_dir or (repo_root / "data" / "scores" / run_id)
            report_dir = args.report_dir or (repo_root / "data" / "scores" / run_id / "reports")
            res_base = run_rarity_baseline_pipeline(
                events_dir=events_dir,
                scores_output_dir=scores_out,
                report_dir=report_dir,
                config=config,
                rarity_config=rarity_cfg,
                run_id=run_id,
                seed=args.seed,
                batch_size=args.batch_size,
                logger=logger,
            )
            summary = {
                "stage": "rarity-baseline",
                "run_id": res_base.run_id,
                "calibration_count": res_base.calibration_count,
                "test_count": res_base.test_count,
                "scores_dir": res_base.scores_dir.as_posix(),
                "report_dir": res_base.report_dir.as_posix(),
            }
            print(json.dumps(summary, indent=2))
            return 0

        parser.error(f"Unknown stage: {stage}")
        return 2
    except ConfigError as exc:
        log_stage_event(
            logger,
            logging.ERROR,
            str(exc),
            stage=stage,
            run_id=run_id,
            error_code=exc.error_code,
        )
        return 2
    except (
        IngestError,
        QuarantineThresholdExceededError,
        EntityResolutionError,
        LabelJoinError,
        BaselineExecutionError,
        SchemaContractError,
        AtomicPublishError,
        ValueError,
    ) as exc:
        log_stage_event(
            logger,
            logging.ERROR,
            str(exc),
            stage=stage,
            run_id=run_id,
            error_code=getattr(exc, "error_code", "STAGE_FAILED"),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
