"""Collect Phase 2 progress and results from R2 into results_summary.json.

    ./ecg_env/Scripts/python.exe docs/progress_review/collect_results.py

build_update_deck.js reads the JSON this writes; nothing in the deck is typed
by hand except slide 5's list of running jobs.

* Training: a run counts as done when its test_predictions.parquet is in R2
  under any account prefix (never `_stale_q18/`, which holds the runs the
  A5/B4 shortcut fix replaced).
* Evaluation: each account writes its own results/<task>.csv, one block of
  rows per arch_tier. They are unioned here by (task, tier); a tier present
  in more than one prefix is taken from the newest file, and a disagreement
  between the copies is printed.
* Metrics: the seed mean and std of the `overall` group, for the few
  (task, metric) pairs the deck charts, plus B2's per-SNR curve.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TypedDict

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "dgx_portability"))
from campaign_runs import N_CAMPAIGNS, runs_for  # noqa: E402

R2 = os.environ.get("R2_RESULTS_ROOT", "r2:trimodal-results")
PREFIXES = ["", "acct2/", "acct3/", "acct3b/", "data-laptop/"]
OUT = Path(__file__).with_name("results_summary.json")

# (task, metric) pairs the deck charts, read from the `overall` group.
CHARTED: dict[str, list[str]] = {
    "A1_ecg_diagnosis": ["auroc", "auprc"],
    "A6_risk_stratification": ["auroc", "auprc"],
    "B1_measurement_blind": ["mae"],
    "A4_event_localization": ["r_peak_f1"],
    "A5_cross_modal_verification": ["auroc"],
    "B4_cross_modal_verification": ["auroc"],
    "B5_contradiction_detection": ["auroc"],
}
B2_TASK, B2_METRIC = "B2_noise_robustness", "macro_auprc"

RunKey = tuple[str, str, int]
SetupKey = tuple[str, str]


class CampaignStatus(TypedDict):
    runs_done: int
    runs_total: int
    setups_evaluated: int
    setups_total: int


def rclone(*args: str) -> str:
    return subprocess.run(["rclone", *args], capture_output=True, text=True,
                          check=True).stdout


def trained_runs() -> set[RunKey]:
    done: set[RunKey] = set()
    for prefix in PREFIXES:
        listing = rclone("lsf", "-R", "--files-only", "--include",
                         "test_predictions.parquet", f"{R2}/{prefix}model_runs/")
        for line in listing.splitlines():
            parts = line.split("/")
            if len(parts) == 4 and parts[2].startswith("seed_"):
                done.add((parts[0], parts[1], int(parts[2].removeprefix("seed_"))))
    return done


def merged_results(workdir: Path) -> dict[SetupKey, pd.DataFrame]:
    """Newest rows per (task, tier) across every prefix's results/."""
    newest: dict[SetupKey, tuple[float, str, pd.DataFrame]] = {}
    for prefix in PREFIXES:
        local = workdir / (prefix.strip("/") or "root")
        rclone("copy", "--include", "*.csv", f"{R2}/{prefix}results", str(local))
        for csv in sorted(local.glob("*.csv")):
            mtime = csv.stat().st_mtime
            table = pd.read_csv(csv, dtype=str, keep_default_na=False)
            for tier, rows in table.groupby("arch_tier"):
                key = (csv.stem, str(tier))
                if key in newest:
                    _, other_prefix, other = newest[key]
                    if not other.reset_index(drop=True).equals(rows.reset_index(drop=True)):
                        print(f"note: {key} differs between {other_prefix or 'root'} "
                              f"and {prefix or 'root'}; keeping the newer file")
                    if newest[key][0] >= mtime:
                        continue
                newest[key] = (mtime, prefix, rows)
    return {key: rows for key, (_, _, rows) in newest.items()}


def campaign_status(done: set[RunKey], evaluated: set[SetupKey]) -> dict[int, CampaignStatus]:
    status: dict[int, CampaignStatus] = {}
    for campaign in range(1, N_CAMPAIGNS + 1):
        runs = {(task, tier, seed) for task, tier, seed, _ in runs_for(campaign)}
        setups = {(task, tier) for task, tier, _ in runs}
        status[campaign] = CampaignStatus(
            runs_done=len(runs & done), runs_total=len(runs),
            setups_evaluated=len(setups & evaluated), setups_total=len(setups))
    return status


def overall_metrics(results: dict[SetupKey, pd.DataFrame]) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]]:
    """task -> tier -> metric -> head -> [seed mean, seed std]."""
    out: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    for (task, tier), rows in sorted(results.items()):
        metrics = CHARTED.get(task)
        if metrics is None:
            continue
        overall = rows[(rows["group_key"] == "overall") & rows["metric"].isin(metrics)]
        for _, row in overall.iterrows():
            out.setdefault(task, {}).setdefault(tier, {}).setdefault(row["metric"], {})[
                row["head"]] = [float(row["value_mean"]), float(row["value_std"] or 0)]
    return out


def b2_snr_curves(results: dict[SetupKey, pd.DataFrame]) -> dict[str, dict[str, dict[str, float]]]:
    """tier -> head -> snr_db -> seed-mean macro AUPRC; snr -1 is the clean signal."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for (task, tier), rows in sorted(results.items()):
        if task != B2_TASK:
            continue
        snr = rows[(rows["group_key"] == "snr_db") & (rows["metric"] == B2_METRIC)]
        for _, row in snr.iterrows():
            out.setdefault(tier, {}).setdefault(row["head"], {})[row["group_value"]] = float(row["value_mean"])
    return out


def main() -> int:
    done = trained_runs()
    with tempfile.TemporaryDirectory() as tmp:
        results = merged_results(Path(tmp))
    status = campaign_status(done, set(results))
    summary = {
        "checked": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "campaigns": status,
        "runs_done": sum(s["runs_done"] for s in status.values()),
        "runs_total": sum(s["runs_total"] for s in status.values()),
        "setups_evaluated": sum(s["setups_evaluated"] for s in status.values()),
        "setups_total": sum(s["setups_total"] for s in status.values()),
        "overall": overall_metrics(results),
        "b2_snr": b2_snr_curves(results),
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"runs {summary['runs_done']}/{summary['runs_total']}, "
          f"setups evaluated {summary['setups_evaluated']}/{summary['setups_total']} -> {OUT}")
    for campaign, s in status.items():
        print(f"  campaign {campaign:2d}: runs {s['runs_done']}/{s['runs_total']}, "
              f"evaluated {s['setups_evaluated']}/{s['setups_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
