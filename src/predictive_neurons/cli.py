"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import Config
from .data import load_dataset
from .evaluation import run_study
from .plots import write_all_plots


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def cmd_info(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    dataset = load_dataset(cfg.data)
    report = run_study(dataset, cfg)

    out_dir = Path(cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["subset_curve"]).to_csv(out_dir / "subset_curve.csv", index=False)
    pd.DataFrame(report["ablation"]["rows"]).to_csv(out_dir / "ablation.csv", index=False)
    write_all_plots(report, out_dir)

    print(f"Wrote results to {out_dir}")
    print(pd.DataFrame(report["subset_curve"])[["k", "method", "accuracy", "null_mean", "z_score", "p_value"]].to_string(index=False))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    paths = write_all_plots(report, report_path.parent)
    for p in paths:
        print(f"Wrote {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predictive-neurons",
        description="Sparse sufficiency and population redundancy in V1 directional decoding.",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print resolved config")
    p_info.add_argument("--config", required=True)
    p_info.set_defaults(func=cmd_info)

    p_run = sub.add_parser("run", help="Run the full study and generate plots")
    p_run.add_argument("--config", required=True)
    p_run.set_defaults(func=cmd_run)

    p_plot = sub.add_parser("plot", help="Regenerate plots from report.json")
    p_plot.add_argument("--report", required=True)
    p_plot.set_defaults(func=cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
