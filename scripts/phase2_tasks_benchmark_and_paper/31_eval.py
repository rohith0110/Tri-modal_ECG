"""Stage P2.9 — the unified evaluation entry point (spec §7).

    ./ecg_env/Scripts/python.exe scripts/phase2_tasks_benchmark_and_paper/31_eval.py \
        --task A1_ecg_diagnosis --arch-tier multimodal_fusion_12lead

Reads the per-seed `test_predictions.parquet` files a run left behind, and for
every (head, group) emits the §1.1 row: the metric's mean +/- std across the
three seeds, the pooled-prediction patient-level bootstrap CI, and the
per-subgroup breakdown. Output is `outputs/results/<task>.csv`.

Two rules are enforced here rather than assumed:

* **The bootstrap resamples subjects.** `_dataset_lib/bootstrap.py` refuses a
  frame with no `subject_id`; an ECG-level interval is CRITICAL under §11.2.
* **Thresholds are not re-tuned.** This script never calls `select_threshold`.
  It reads `y_pred_label_<head>` and `threshold_<head>`, both written by
  `30_train.py` from the VALIDATION split, and records the threshold it used in
  every row so a reviewer can diff it against `threshold_audit.md`.

The §7.3-§7.6 regimes ride on the same machinery: a regime, an SQI tier, a
corruption cell, a difficulty tier and a negative type are all just group keys.
§7.4's fiducial matcher, §7.6's calibration block and §7.5's retrieval check are
the three that need more than a group-by, and each has its own function below.

Idempotent (§8.6): re-running overwrites `outputs/results/<task>.csv` from the
prediction files, which it never modifies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _dataset_lib import build_common as bc                            # noqa: E402
from _dataset_lib.bootstrap import patient_bootstrap, pooled_across_seeds  # noqa: E402
from _dataset_lib.task_spec import B3_QUERIES, get_task                # noqa: E402
from _train_lib import calibration as cal                              # noqa: E402
from _train_lib import metrics as M                                    # noqa: E402
from _train_lib.trainer import head_present                            # noqa: E402

MODEL_RUNS = bc.PROJECT_ROOT / "outputs" / "model_runs"
RESULTS_DIR = bc.PROJECT_ROOT / "outputs" / "results"
EVAL_CONFIG_DIR = bc.CONFIG_DIR / "eval_configs"
FIGURES_DIR = bc.PROJECT_ROOT / "outputs" / "figures"

RESULT_COLUMNS = [
    "task", "arch_tier", "lead_subset", "head", "metric", "group_key", "group_value",
    "n_rows", "n_subjects", "n_positive", "value_mean", "value_std", "pooled_point",
    "ci_low", "ci_high", "ci_method", "n_jackknife_groups", "n_seeds", "seeds",
    "threshold", "signal_input_modality", "image_input_modality", "text_encoder",
]

TASK_EVAL_CONFIG = {
    "A3_lab_abnormality": "A6_risk.yaml",
    "A4_event_localization": "A4_fiducial.yaml",
    "A5_cross_modal_verification": "cross_modal.yaml",
    "A6_risk_stratification": "A6_risk.yaml",
    "B2_noise_robustness": "B2_robustness.yaml",
    "B4_cross_modal_verification": "cross_modal.yaml",
    "B6_difficulty_stratified": "cross_modal.yaml",
}


# -----------------------------------------------------------------------------
# discovery
# -----------------------------------------------------------------------------
def run_root(dev: bool) -> Path:
    return MODEL_RUNS / "_dev" if dev else MODEL_RUNS


def find_seed_predictions(task: str, arch_tier: str, dev: bool,
                          seeds: Iterable[int] | None = None) -> dict[int, Path]:
    base = run_root(dev) / task / arch_tier
    found: dict[int, Path] = {}
    if not base.is_dir():
        return found
    # The algorithmic tier has no seeds (§5.1: "run once on test set, no seed
    # variability"), so it writes its prediction file at the tier root and
    # records seed = -1.
    flat = base / "test_predictions.parquet"
    if flat.exists():
        return {-1: flat}
    for directory in sorted(base.glob("seed_*")):
        try:
            seed = int(directory.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if seeds and seed not in set(seeds):
            continue
        path = directory / "test_predictions.parquet"
        if path.exists():
            found[seed] = path
    return found


def discover_arch_tiers(task: str, dev: bool) -> list[str]:
    base = run_root(dev) / task
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir()
                  if d.is_dir() and (any(d.glob("seed_*/test_predictions.parquet"))
                                     or (d / "test_predictions.parquet").exists()))


def load_eval_config(task: str) -> dict[str, Any]:
    config = yaml.safe_load((EVAL_CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    extra = TASK_EVAL_CONFIG.get(task)
    if extra:
        config["task_specific"] = yaml.safe_load(
            (EVAL_CONFIG_DIR / extra).read_text(encoding="utf-8"))
        config["task_specific_file"] = extra
    return config


# -----------------------------------------------------------------------------
# metric callables over a prediction frame
# -----------------------------------------------------------------------------
MATCH_FIELDS = ("tp", "fp", "fn", "mean_abs_error_ms")
# (truth, prediction) columns the peak_seq metrics match.
EVENT_PAIRS = (("y_true_r_peaks_lead2", "y_pred_r_peaks"),
               ("y_true_qrs_onsets_lead2", "y_pred_qrs_onsets"),
               ("y_true_qrs_offsets_lead2", "y_pred_qrs_offsets"))


def _match_columns(true_col: str) -> dict[str, str]:
    return {field: f"_match__{true_col}__{field}" for field in MATCH_FIELDS}


def add_event_match_columns(frame: pd.DataFrame, true_col: str, pred_col: str) -> pd.DataFrame:
    """Each row's `match_events` result, stored as columns.

    A study's match depends on that row alone, and a bootstrap resample only
    picks rows, so aggregating the stored per-row results is the same number
    as re-matching every resample -- which cost ~6 s per call on A4's 165k
    pooled rows, i.e. ~17 CPU-hours per 10,000-iteration unit (2026-11-20).
    """
    matches = [M.match_events(np.asarray(t), np.asarray(p))
               for t, p in zip(frame[true_col], frame[pred_col])]
    return frame.assign(**{column: np.array([m[field] for m in matches], dtype="float64")
                           for field, column in _match_columns(true_col).items()})


BIN_PREFIX = "_bins__"
_BIN_IOU, _BIN_TRUE_EMPTY, _BIN_PRED_ANY = (f"{BIN_PREFIX}iou", f"{BIN_PREFIX}true_empty",
                                            f"{BIN_PREFIX}pred_any")


def _bin_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(truth, predicted) 0/1 bin matrices: the label column if written, else proba >= 0.5."""
    truth = np.array(frame["y_true_bins"].tolist(), dtype="float64")
    predicted = np.array(frame["y_pred_label_bins"].tolist(), dtype="float64") \
        if "y_pred_label_bins" in frame.columns else \
        (np.array(frame["y_pred_proba_bins"].tolist(), dtype="float64") >= 0.5).astype(float)
    return truth, predicted


def _bin_value_columns(kind: str, width: int) -> list[str]:
    return [f"{BIN_PREFIX}{kind}_{k}" for k in range(width)]


def add_bin_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Each row's B3 bin quantities, stored as scalar columns.

    Every B3 metric is a per-row value averaged over rows (IoU, IoU >= t, the
    no-evidence hit) or AUPRC over the rows' bins laid end to end, and a
    bootstrap resample only picks rows -- so reading these stored columns gives
    the same numbers as rebuilding the bin matrices from 1.8M list cells on
    every resample, which cost ~2.5 s per call on one seed's 600k rows: ~42
    CPU-hours per 10,000-iteration unit (2026-11-26).
    """
    if frame.empty:
        return frame.assign(**{_BIN_IOU: np.empty(0, dtype="float64"),
                               _BIN_TRUE_EMPTY: np.empty(0, dtype=bool),
                               _BIN_PRED_ANY: np.empty(0, dtype=bool)})
    truth, predicted = _bin_arrays(frame)
    columns: dict[str, np.ndarray] = {
        _BIN_IOU: np.array([M.bin_iou(t, p) for t, p in zip(truth, predicted)], dtype="float64"),
        _BIN_TRUE_EMPTY: ~truth.astype(bool).any(axis=1),
        _BIN_PRED_ANY: predicted.astype(bool).any(axis=1),
    }
    if "y_pred_proba_bins" in frame.columns:
        # Native dtypes, exactly what `np.array(column.tolist())` hands `M.auprc`.
        raw_truth = np.array(frame["y_true_bins"].tolist())
        raw_proba = np.array(frame["y_pred_proba_bins"].tolist())
        for kind, matrix in (("true", raw_truth), ("proba", raw_proba)):
            for column, values in zip(_bin_value_columns(kind, matrix.shape[1]), matrix.T):
                columns[column] = values
    return frame.assign(**columns)


def _with_bin_columns(frame: pd.DataFrame) -> pd.DataFrame:
    return frame if _BIN_IOU in frame.columns else add_bin_columns(frame)


def _bin_matrix(frame: pd.DataFrame, kind: str) -> np.ndarray:
    prefix = f"{BIN_PREFIX}{kind}_"                   # not `_bins__true_empty`
    width = sum(1 for column in frame.columns
                if column.startswith(prefix) and column[len(prefix):].isdigit())
    return frame[_bin_value_columns(kind, width)].to_numpy()


def with_rows_path(metric_fn: Callable[[pd.DataFrame], float],
                   build: Callable[[pd.DataFrame], Callable[[np.ndarray], float] | None]
                   ) -> Callable[[pd.DataFrame], float]:
    """Give ``metric_fn`` an ``on_rows(frame, rows)`` that the bootstrap can call.

    ``build(frame)`` prepares a function of the resampled row indices that
    returns ``metric_fn(frame.take(rows))`` without materialising the resampled
    frame (or None when the shortcut does not apply, e.g. non-0/1 labels). The
    bootstrap checks the two against each other on its first replicate.
    """
    prepared: dict[str, Any] = {}

    def on_rows(frame: pd.DataFrame, rows: np.ndarray) -> float:
        if prepared.get("frame") is not frame:
            prepared.clear()
            prepared.update(frame=frame, value=build(frame))
        value = prepared["value"]
        if value is None:
            return float(metric_fn(frame.take(rows)))
        return value(rows)

    metric_fn.on_rows = on_rows
    return metric_fn


def with_counts_path(metric_fn: Callable[[pd.DataFrame], float],
                     build: Callable[[pd.DataFrame], Callable[[np.ndarray], float] | None]
                     ) -> Callable[[pd.DataFrame], float]:
    """`with_rows_path` for a ``build`` whose function takes per-row draw counts."""
    def by_rows(frame: pd.DataFrame) -> Callable[[np.ndarray], float] | None:
        value = build(frame)
        if value is None:
            return None
        return lambda rows: value(np.bincount(rows, minlength=len(frame)))

    return with_rows_path(metric_fn, by_rows)


def head_metric_fns(spec, head) -> dict[str, Callable[[pd.DataFrame], float]]:
    """The metric functions for one head, keyed by the name that lands in the CSV."""
    name = head.name

    if head.kind == "binary":
        def _valid(frame: pd.DataFrame) -> pd.DataFrame:
            return frame[frame[f"valid_{name}"].to_numpy(dtype=bool)]

        def _auprc(frame: pd.DataFrame) -> float:
            part = _valid(frame)
            return M.auprc(part[f"y_true_{name}"], part[f"y_pred_proba_{name}"])

        def _auprc_on_counts(frame: pd.DataFrame) -> Callable[[np.ndarray], float] | None:
            curve = M.ResampledAveragePrecision(
                frame[f"y_true_{name}"].to_numpy(),
                frame[f"y_pred_proba_{name}"].to_numpy(dtype="float64"),
                frame[f"valid_{name}"].to_numpy(dtype=bool))
            return curve.value if curve.usable else None

        label_column = f"y_pred_label_{name}"
        Arrays = tuple[np.ndarray, np.ndarray, np.ndarray | None]

        def _arrays(frame: pd.DataFrame) -> Arrays:
            """(truth, proba, label-or-None) over the head's valid rows, in frame order."""
            part = _valid(frame)
            label = part[label_column].to_numpy() if label_column in part.columns else None
            return (part[f"y_true_{name}"].to_numpy(),
                    part[f"y_pred_proba_{name}"].to_numpy(), label)

        def _rows_path(compute: Callable[[np.ndarray, np.ndarray, np.ndarray | None], float]
                       ) -> Callable[[pd.DataFrame], float]:
            """``compute`` over the valid rows, plus an `on_rows` that indexes the
            columns with the resampled rows instead of copying the frame (~1.8 s
            per resample of B4's 4.5M pooled rows) -- the same values, in the
            same order, that `frame.take(rows)` would hold."""
            def _build(frame: pd.DataFrame) -> Callable[[np.ndarray], float]:
                valid = frame[f"valid_{name}"].to_numpy(dtype=bool)
                truth = frame[f"y_true_{name}"].to_numpy()
                proba = frame[f"y_pred_proba_{name}"].to_numpy()
                label = frame[label_column].to_numpy() if label_column in frame.columns else None

                def _value(rows: np.ndarray) -> float:
                    picked = rows[valid[rows]]
                    return compute(truth[picked], proba[picked],
                                   None if label is None else label[picked])
                return _value

            return with_rows_path(lambda frame: compute(*_arrays(frame)), _build)

        def _f1(truth: np.ndarray, _proba: np.ndarray, label: np.ndarray | None) -> float:
            if label is None or truth.size == 0:
                return float("nan")
            from sklearn.metrics import f1_score

            if len(np.unique(truth)) < 2:
                return float("nan")
            return float(f1_score(truth, label, zero_division=0))

        return {
            "auprc": with_counts_path(_auprc, _auprc_on_counts),
            "auroc": _rows_path(lambda truth, proba, _label: M.auroc(truth, proba)),
            "f1_at_val_threshold": _rows_path(_f1),
            "ece": _rows_path(lambda truth, proba, _label:
                              M.expected_calibration_error(truth, proba)),
            "brier": _rows_path(lambda truth, proba, _label: M.brier(truth, proba)),
        }

    if head.kind == "multiclass":
        classes = list(head.classes)

        def _proba(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            part = frame[frame[f"valid_{name}"].to_numpy(dtype=bool)]
            truth = part[f"y_true_index_{name}"].to_numpy()
            proba = np.column_stack([part[f"y_pred_proba_{name}__{c}"].to_numpy()
                                     for c in classes]) if len(part) else np.zeros((0, len(classes)))
            return truth, proba

        def _macro(frame: pd.DataFrame) -> float:
            truth, proba = _proba(frame)
            return M.multiclass_macro_auprc(truth, proba, len(classes))

        def _accuracy(frame: pd.DataFrame) -> float:
            truth, proba = _proba(frame)
            return float((proba.argmax(axis=1) == truth).mean()) if truth.size else float("nan")

        def _curves(frame: pd.DataFrame) -> list[M.ResampledAveragePrecision] | None:
            valid = frame[f"valid_{name}"].to_numpy(dtype=bool)
            truth = frame[f"y_true_index_{name}"].to_numpy()
            curves = [M.ResampledAveragePrecision(
                (truth == i).astype("int64"),
                frame[f"y_pred_proba_{name}__{c}"].to_numpy(dtype="float64"), valid)
                for i, c in enumerate(classes)]
            return curves if all(curve.usable for curve in curves) else None

        def _macro_on_counts(frame: pd.DataFrame) -> Callable[[np.ndarray], float] | None:
            curves = _curves(frame)
            if curves is None:
                return None

            def value(counts: np.ndarray) -> float:
                values = [v for v in (curve.value(counts) for curve in curves) if np.isfinite(v)]
                return float(np.mean(values)) if values else float("nan")
            return value

        def _accuracy_on_counts(frame: pd.DataFrame) -> Callable[[np.ndarray], float]:
            valid = frame[f"valid_{name}"].to_numpy(dtype=bool)
            proba = np.column_stack([frame[f"y_pred_proba_{name}__{c}"].to_numpy()
                                     for c in classes])
            correct = valid & (proba.argmax(axis=1) == frame[f"y_true_index_{name}"].to_numpy())

            def value(counts: np.ndarray) -> float:
                scored = int(counts[valid].sum())
                return float(int(counts[correct].sum()) / scored) if scored else float("nan")
            return value

        fns = {"macro_auprc": with_counts_path(_macro, _macro_on_counts),
               "accuracy": with_counts_path(_accuracy, _accuracy_on_counts)}
        for index, class_name in enumerate(classes):
            def _class_auprc(frame: pd.DataFrame, i=index) -> float:
                truth, proba = _proba(frame)
                return M.auprc((truth == i).astype("int64"), proba[:, i]) if truth.size \
                    else float("nan")

            def _class_on_counts(frame: pd.DataFrame, i=index) -> Callable[[np.ndarray], float] | None:
                curves = _curves(frame)
                return None if curves is None else curves[i].value
            fns[f"auprc__{class_name}"] = with_counts_path(_class_auprc, _class_on_counts)
        return fns

    if head.kind == "regression":
        # Plan A/B §5.4 / §7.1. Every value is in real units (bpm / ms) -- the
        # trainer inverted the standardisation before writing the frame.
        def _pair(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            part = frame[frame[f"valid_{name}"].to_numpy(dtype=bool)]
            return (part[f"y_true_{name}"].to_numpy(dtype="float64"),
                    part[f"y_pred_{name}"].to_numpy(dtype="float64"))

        def _metric(key: str):
            def _fn(frame: pd.DataFrame) -> float:
                stats = M.regression_metrics(*_pair(frame), tolerance=head.tolerance,
                                             units=head.units)
                return float(stats.get(key, float("nan")))
            return _fn

        keys = ["mae", "rmse", "r2", "pearson_r", "spearman_r",
                "bias", "sd_diff", "loa_lower", "loa_upper"]
        if head.tolerance is not None:
            keys.append(f"pct_within_{head.tolerance:g}")
        return {key: _metric(key) for key in keys}

    if head.kind == "peak_seq":
        def _matches(frame: pd.DataFrame, true_col: str, pred_col: str) -> dict[str, float]:
            columns = _match_columns(true_col)
            if columns["tp"] not in frame:
                frame = add_event_match_columns(frame, true_col, pred_col)
            return M.aggregate_event_counts(
                *(frame[columns[field]].to_numpy(dtype="float64") for field in MATCH_FIELDS))

        return {
            "r_peak_f1": lambda f: _matches(f, "y_true_r_peaks_lead2", "y_pred_r_peaks")["f1"],
            "r_peak_precision": lambda f: _matches(f, "y_true_r_peaks_lead2",
                                                   "y_pred_r_peaks")["precision"],
            "r_peak_recall": lambda f: _matches(f, "y_true_r_peaks_lead2",
                                                "y_pred_r_peaks")["recall"],
            "r_peak_mean_abs_error_ms": lambda f: _matches(
                f, "y_true_r_peaks_lead2", "y_pred_r_peaks")["mean_abs_error_ms"],
            "qrs_onset_f1": lambda f: _matches(f, "y_true_qrs_onsets_lead2",
                                               "y_pred_qrs_onsets")["f1"],
            "qrs_offset_f1": lambda f: _matches(f, "y_true_qrs_offsets_lead2",
                                                "y_pred_qrs_offsets")["f1"],
        }

    if head.kind == "bins":
        # Same arithmetic as M.miou / recall_at_iou / no_evidence_accuracy, read
        # from the per-row columns `add_bin_columns` stores (see its docstring).
        # The `on_rows` paths index the stored arrays with the resampled rows --
        # the very values, in the very order, that `frame.take(rows)` would hold.
        def _ious(frame: pd.DataFrame) -> np.ndarray:
            return _with_bin_columns(frame)[_BIN_IOU].to_numpy(dtype="float64")

        def _miou_of(ious: np.ndarray) -> float:
            return float(np.mean(ious))

        def _miou(frame: pd.DataFrame) -> float:
            return _miou_of(_ious(frame))

        def _miou_on_rows(frame: pd.DataFrame) -> Callable[[np.ndarray], float]:
            ious = _ious(frame)
            return lambda rows: _miou_of(ious[rows])

        def _recall(threshold: float) -> Callable[[pd.DataFrame], float]:
            def _fn(frame: pd.DataFrame) -> float:
                return float(np.mean(_ious(frame) >= threshold))

            def _on_rows(frame: pd.DataFrame) -> Callable[[np.ndarray], float]:
                hits = _ious(frame) >= threshold
                return lambda rows: float(np.mean(hits[rows]))

            return with_rows_path(_fn, _on_rows)

        def _no_evidence_of(empty: np.ndarray, pred_any: np.ndarray) -> float:
            if not empty.any():
                return float("nan")
            return float(np.mean(~pred_any[empty]))

        def _evidence_flags(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            stored = _with_bin_columns(frame)
            return (stored[_BIN_TRUE_EMPTY].to_numpy(dtype=bool),
                    stored[_BIN_PRED_ANY].to_numpy(dtype=bool))

        def _no_evidence(frame: pd.DataFrame) -> float:
            return _no_evidence_of(*_evidence_flags(frame))

        def _no_evidence_on_rows(frame: pd.DataFrame) -> Callable[[np.ndarray], float]:
            empty, pred_any = _evidence_flags(frame)
            return lambda rows: _no_evidence_of(empty[rows], pred_any[rows])

        def _bin_auprc(frame: pd.DataFrame) -> float:
            stored = _with_bin_columns(frame)
            return M.auprc(_bin_matrix(stored, "true").ravel(),
                           _bin_matrix(stored, "proba").ravel())

        def _bin_auprc_on_counts(frame: pd.DataFrame) -> Callable[[np.ndarray], float] | None:
            stored = _with_bin_columns(frame)
            truth, proba = _bin_matrix(stored, "true"), _bin_matrix(stored, "proba")
            width = truth.shape[1]
            curve = M.ResampledAveragePrecision(truth.ravel(), proba.ravel(),
                                                np.ones(truth.size, dtype=bool))
            if not curve.usable or width == 0:
                return None
            # Each drawn row contributes all of its bins, laid out row-major.
            return lambda counts: curve.value(np.repeat(counts, width))

        return {
            "mIoU": with_rows_path(_miou, _miou_on_rows),
            "recall_at_iou_0.3": _recall(0.3),
            "recall_at_iou_0.5": _recall(0.5),
            "no_evidence_accuracy": with_rows_path(_no_evidence, _no_evidence_on_rows),
            "bin_auprc": with_counts_path(_bin_auprc, _bin_auprc_on_counts),
        }

    if head.kind == "span":
        def _iou(frame: pd.DataFrame) -> float:
            part = frame[frame[f"valid_{name}"].to_numpy(dtype=bool)]
            values = [M.char_iou((ts, te), (ps, pe)) for ts, te, ps, pe in zip(
                part["y_true_span_start_norm"], part["y_true_span_end_norm"],
                part["y_pred_span_start_norm"], part["y_pred_span_end_norm"])]
            finite = [v for v in values if np.isfinite(v)]
            return float(np.mean(finite)) if finite else float("nan")

        return {"mean_char_iou": _iou}

    raise ValueError(f"no metric set for head kind {head.kind!r}")      # pragma: no cover


def n_positive_for(head, frame: pd.DataFrame) -> int:
    if head.kind == "binary" and f"y_true_{head.name}" in frame.columns:
        valid = frame[f"valid_{head.name}"].to_numpy(dtype=bool)
        return int((frame[f"y_true_{head.name}"].to_numpy()[valid] > 0).sum())
    if head.kind == "multiclass" and f"y_true_index_{head.name}" in frame.columns:
        valid = frame[f"valid_{head.name}"].to_numpy(dtype=bool)
        return int((frame[f"y_true_index_{head.name}"].to_numpy()[valid] >= 0).sum())
    if head.kind == "regression" and f"valid_{head.name}" in frame.columns:
        # A regression head has no "positives"; §1.1 wants the scored n.
        return int(frame[f"valid_{head.name}"].to_numpy(dtype=bool).sum())
    return int(len(frame))


# -----------------------------------------------------------------------------
# the §1.1 row builder
# -----------------------------------------------------------------------------
def evaluate_group(spec, head, metric_name: str, metric_fn, per_seed: dict[int, pd.DataFrame],
                   pooled: pd.DataFrame, group_key: str, group_value: Any,
                   settings: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    values = [metric_fn(frame) for frame in per_seed.values()]
    finite = [v for v in values if np.isfinite(v)]
    n_positive = n_positive_for(head, pooled)

    boot = patient_bootstrap(
        pooled, metric_fn,
        n_iter=int(settings["n_iter"]), ci_method=settings["method"],
        seed=int(settings["seed"]), level=float(settings["level"]),
        n_positive=n_positive,
        n_jackknife_groups=int(settings.get("delete_d_groups", 200)))

    return {
        "task": spec.key, "arch_tier": meta["arch_tier"], "lead_subset": meta["lead_subset"],
        "head": head.name, "metric": metric_name,
        "group_key": group_key, "group_value": group_value,
        "n_rows": int(len(pooled) / max(len(per_seed), 1)),
        "n_subjects": int(pooled["subject_id"].nunique()),
        "n_positive": int(n_positive / max(len(per_seed), 1)),
        "value_mean": float(np.mean(finite)) if finite else float("nan"),
        "value_std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
        "pooled_point": boot["point"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
        "ci_method": boot["method_used"], "n_jackknife_groups": boot["n_jackknife_groups"],
        "n_seeds": len(per_seed), "seeds": ",".join(str(s) for s in sorted(per_seed)),
        "threshold": meta["thresholds"].get(head.name),
        "signal_input_modality": meta["signal_input_modality"],
        "image_input_modality": meta["image_input_modality"],
        "text_encoder": meta["text_encoder"],
    }


def subgroup_values(spec, pooled: pd.DataFrame, settings: dict[str, Any]) -> list[tuple[str, Any]]:
    """(group_key, group_value) pairs for the §7.1 subgroup breakdown."""
    pairs: list[tuple[str, Any]] = [("overall", "all")]
    for key in settings["keys"]:
        if key not in pooled.columns:
            continue
        counts = pooled[key].value_counts(dropna=True)
        if key == "cart_id":
            counts = counts.head(int(settings.get("cart_id_top_n", 5)))
        for value, count in counts.items():
            if count >= int(settings.get("min_rows_per_group", 50)):
                pairs.append((key, value))
    for key in spec.subgroup_columns:
        if key in pooled.columns and key not in settings["keys"]:
            for value, count in pooled[key].value_counts(dropna=True).items():
                if count >= int(settings.get("min_rows_per_group", 50)):
                    pairs.append((key, value))
    seen, unique = set(), []
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            unique.append(pair)
    return unique


def resolve_jobs(requested: int) -> int:
    """Workers to use: what was asked, else the cores Slurm allocated.

    `os.cpu_count()` reports the whole 256-core node, not this job's share, so
    using it would oversubscribe the allocation and slow every other job on the
    box. SLURM_CPUS_PER_TASK is the honest number.
    """
    if requested and requested > 0:
        return requested
    allocated = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE")
    try:
        return max(1, int(allocated))
    except (TypeError, ValueError):
        return 1


# Set by evaluate_arch immediately before the pool is created; the workers
# inherit it through fork rather than receiving it as pickled arguments.
_UNIT_CTX: dict[str, Any] = {}


_NAMED_COLUMN_KINDS = ("binary", "multiclass", "regression")


def unit_columns(head, metric_fn, frame: pd.DataFrame, group_key: str) -> list[str] | None:
    """The columns one unit reads, or None to keep the whole frame.

    Every bootstrap iteration copies the frame it resamples; A3's 362-column
    prediction frame cost ~3 s per copy, ~8 CPU-hours per 10,000-iteration
    unit across 2,940 units (2026-11-20). Heads whose columns carry the head
    name keep only those plus `subject_id` and the subgroup column -- and only
    if the metric and positive count on the narrowed frame equal the full
    frame's, so a metric reading some other column falls back instead of
    changing a number.
    """
    if frame.empty:
        return None
    if head.kind == "bins":
        keep = [c for c in frame.columns
                if c.startswith(BIN_PREFIX) or c in ("subject_id", group_key)]
    elif head.kind in _NAMED_COLUMN_KINDS:
        keep = [c for c in frame.columns if head.name in c or c in ("subject_id", group_key)]
    else:
        return None
    try:
        narrow = frame[keep]
        full_value, narrow_value = metric_fn(frame), metric_fn(narrow)
    except KeyError:
        return None
    same = full_value == narrow_value or (np.isnan(full_value) and np.isnan(narrow_value))
    if not same or n_positive_for(head, frame) != n_positive_for(head, narrow):
        return None
    return keep


def _compute_unit(index: int) -> dict[str, Any]:
    ctx = _UNIT_CTX
    head, metric_name, metric_fn, group_key, group_value = ctx["units"][index]
    sliced_seeds = {s: _slice(f, group_key, group_value)
                    for s, f in ctx["per_seed"].items()}
    sliced_pooled = _slice(ctx["pooled"], group_key, group_value)
    keep = unit_columns(head, metric_fn, sliced_pooled, group_key)
    if keep is not None:
        sliced_seeds = {s: f[keep] for s, f in sliced_seeds.items()}
        sliced_pooled = sliced_pooled[keep]
    return evaluate_group(ctx["spec"], head, metric_name, metric_fn,
                          sliced_seeds, sliced_pooled, group_key, group_value,
                          ctx["settings"], ctx["meta"])


def checkpoint_path(task: str, arch_tier: str, dev: bool) -> Path:
    directory = (RESULTS_DIR / "_dev" if dev else RESULTS_DIR) / ".eval_checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{task}__{arch_tier}.jsonl"


def predictions_fingerprint(prediction_paths: dict[int, Path]) -> str:
    """Content hash of the per-seed prediction files one evaluation reads.

    A checkpointed unit is only valid for the predictions it was computed from.
    The bootstrap stamp alone could not see a retrain: when the A5/B4 image
    tiers were retrained on the §12.12 rows (open question 18), a leftover
    `.eval_checkpoints` file from the shortcut-trained seeds would have been
    adopted unit for unit, and the shortcut numbers reported for the new
    models. Hashing the bytes, not the path or mtime, keeps the
    `--extra-checkpoint` split across accounts working: the same predictions
    copied or symlinked into another home hash the same.
    """
    digest = hashlib.sha256()
    for seed in sorted(prediction_paths):
        digest.update(f"seed={seed}\0".encode())
        with Path(prediction_paths[seed]).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:20]


def load_checkpoint(task: str, arch_tier: str, dev: bool,
                    settings: dict[str, Any],
                    path: Path | None = None,
                    predictions: str | None = None) -> dict[str, dict[str, Any]]:
    """Units already computed for this (task, tier) UNDER THE SAME SETTINGS.

    An evaluation is hours of work and used to be all-or-nothing: it wrote
    nothing until the very end, so a cancelled or preempted job threw away
    everything.

    The settings stamp is not optional. A debug run with `--bootstrap-n 200`
    leaves a checkpoint behind, and without the stamp a later full run would
    happily adopt those 200-iteration CIs as though they were the 10,000 the
    spec locks -- reported numbers, quietly wrong, with nothing to show it. Any
    record whose bootstrap settings differ from the current ones is ignored and
    the unit is recomputed. A truncated final line (killed mid-write) is
    skipped for the same reason: cheaper to redo one unit than to trust it.

    The same goes for the predictions (`predictions_fingerprint`): a record
    computed from different prediction files -- a retrained seed -- is ignored.
    A record with no fingerprint predates 2026-11-19 and is kept, so evals that
    were already days into their units when this landed do not start over; the
    stale A5/B4 checkpoints of that era were archived by hand instead
    (`_stale_q18/`, PHASE2_PROGRESS open question 18).
    """
    path = path or checkpoint_path(task, arch_tier, dev)
    if not path.exists():
        return {}
    stamp = checkpoint_stamp(settings)
    done: dict[str, dict[str, Any]] = {}
    stale = other_predictions = legacy = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue                    # half-written last line
            if record.get("stamp") != stamp:
                stale += 1
                continue
            recorded = record.get("predictions")
            if recorded is None:
                legacy += 1
            elif predictions is not None and recorded != predictions:
                other_predictions += 1
                continue
            done[record["unit"]] = record["row"]
    if stale:
        print(f"  ignoring {stale} checkpointed unit(s) computed under different "
              f"bootstrap settings", file=sys.stderr)
    if other_predictions:
        print(f"  ignoring {other_predictions} checkpointed unit(s) computed from "
              f"different prediction files (a retrained seed)", file=sys.stderr)
    if legacy:
        print(f"  {legacy} checkpointed unit(s) in {path.name} carry no predictions "
              f"fingerprint (written before 2026-11-19); kept", file=sys.stderr)
    return done


def checkpoint_stamp(settings: dict[str, Any]) -> str:
    """The settings a checkpointed number depends on."""
    keys = ("n_iter", "method", "seed", "level", "unit", "fallback")
    return json.dumps({k: settings.get(k) for k in keys}, sort_keys=True, default=str)


def append_checkpoint(task: str, arch_tier: str, dev: bool, unit: str,
                      row: dict[str, Any], stamp: str,
                      predictions: str | None = None) -> None:
    """Append one finished unit. Written by the parent, so it stays serialised."""
    record = {"unit": unit, "row": row, "stamp": stamp}
    if predictions is not None:
        record["predictions"] = predictions
    with checkpoint_path(task, arch_tier, dev).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + chr(10))
        handle.flush()
        os.fsync(handle.fileno())


def clear_checkpoint(task: str, arch_tier: str, dev: bool) -> None:
    checkpoint_path(task, arch_tier, dev).unlink(missing_ok=True)


def plan_units(task: str, arch_tier: str, dev: bool, seeds: list[int] | None,
               eval_config: dict[str, Any],
               bootstrap_override: int | None) -> dict[str, Any] | None:
    """Everything `_compute_unit` reads, rebuilt from disk. None: no predictions.

    Deterministic, so unit index k is the same unit in every process that calls
    it -- what lets a spawned worker (Windows has no fork) rebuild the plan
    itself instead of being sent the metric closures, which cannot be pickled.
    """
    spec = get_task(task)
    prediction_paths = find_seed_predictions(task, arch_tier, dev, seeds)
    if not prediction_paths:
        return None

    per_seed = {seed: pd.read_parquet(path) for seed, path in prediction_paths.items()}
    if task == "B6_difficulty_stratified":
        per_seed = {s: attach_b6_tiers(f, dev) for s, f in per_seed.items()}
    if any(head.kind == "peak_seq" for head in spec.heads):
        for true_col, pred_col in EVENT_PAIRS:
            per_seed = {s: add_event_match_columns(f, true_col, pred_col)
                        if true_col in f and pred_col in f else f
                        for s, f in per_seed.items()}
    if any(head.kind == "bins" for head in spec.heads):
        per_seed = {s: add_bin_columns(f) if "y_true_bins" in f else f
                    for s, f in per_seed.items()}
    pooled = pooled_across_seeds(list(per_seed.values()))

    first = next(iter(per_seed.values()))
    meta = {
        "arch_tier": arch_tier,
        "lead_subset": str(first["lead_subset"].iloc[0]) if "lead_subset" in first else "none",
        "signal_input_modality": _first_or_none(first, "signal_input_modality"),
        "image_input_modality": _first_or_none(first, "image_input_modality"),
        "text_encoder": _first_or_none(first, "text_encoder"),
        "thresholds": {h.name: _first_or_none(first, f"threshold_{h.name}")
                       for h in spec.heads},
    }

    settings = dict(eval_config["bootstrap"])
    settings.update(eval_config["bootstrap"].get("jackknife", {}))
    if bootstrap_override:
        settings["n_iter"] = bootstrap_override
    subgroup_settings = eval_config["subgroups"]
    groups = subgroup_values(spec, pooled, subgroup_settings)

    # One unit = (head, subgroup, metric). Units are independent: each calls
    # patient_bootstrap, which seeds its own RNG from the fixed spec seed, so a
    # unit's numbers do not depend on how many other units ran or in what order.
    # That is what makes both the parallelism below and the resume safe.
    units: list[tuple[Any, str, str, Any, Any]] = []
    absent_heads: list[str] = []
    for head in spec.heads:
        if not head_present(head, pooled):
            # This tier could not serve the head (e.g. A5 text-only has no
            # signal/image for the masked-attribute head), so it wrote no
            # columns for it. Scoring it would invent numbers.
            absent_heads.append(head.name)
            continue
        fns = head_metric_fns(spec, head)
        for group_key, group_value in groups:
            if _slice(pooled, group_key, group_value).empty:
                continue
            for metric_name, metric_fn in fns.items():
                units.append((head, metric_name, metric_fn, group_key, group_value))

    return dict(units=units, per_seed=per_seed, pooled=pooled, spec=spec,
                settings=settings, meta=meta, prediction_paths=prediction_paths,
                n_groups=len(groups), absent_heads=absent_heads)


def _init_spawned_worker(plan_args: tuple) -> None:
    _UNIT_CTX.update(plan_units(*plan_args))


def evaluate_arch(task: str, arch_tier: str, dev: bool, seeds: Iterable[int] | None,
                  eval_config: dict[str, Any], log: logging.Logger,
                  bootstrap_override: int | None = None,
                  jobs: int = 1,
                  shard: tuple[set[int], int] | None = None,
                  extra_checkpoints: Iterable[Path] = ()) -> list[dict[str, Any]]:
    seeds = list(seeds) if seeds is not None else None
    plan_args = (task, arch_tier, dev, seeds, eval_config, bootstrap_override)
    plan = plan_units(*plan_args)
    if plan is None:
        log.warning("%s/%s: no test_predictions.parquet found — nothing to evaluate",
                    task, arch_tier)
        return []
    units, settings = plan["units"], plan["settings"]
    prediction_paths = plan["prediction_paths"]
    log.info("%s/%s: %d seeds, %d pooled rows, %d groups", task, arch_tier,
             len(plan["per_seed"]), len(plan["pooled"]), plan["n_groups"])
    for name in plan["absent_heads"]:
        log.info("%s/%s: head %s absent from the prediction file — skipped",
                 task, arch_tier, name)

    def unit_key(head, metric_name, group_key, group_value) -> str:
        return f"{head.name}|{metric_name}|{group_key}|{group_value}"

    # The worker must be importable at module level: ProcessPoolExecutor pickles
    # the CALLABLE, and a nested function cannot be pickled. Only the unit index
    # crosses the process boundary. Under fork the frames, the metric closures
    # and the spec are inherited (the ~10^5-row pooled frame is not copied per
    # task); under spawn each worker rebuilds them once via plan_units.
    _UNIT_CTX.update(plan)
    compute = _compute_unit

    # ---- resume ------------------------------------------------------------
    stamp = checkpoint_stamp(settings)
    fingerprint = predictions_fingerprint(prediction_paths)
    done = load_checkpoint(task, arch_tier, dev, settings, predictions=fingerprint)
    # Units another account computed (--shard there) are as good as our own:
    # same predictions, same spec seed, same stamp. Copied into our checkpoint
    # so a later resume or the final write does not depend on that file.
    for extra in extra_checkpoints:
        theirs = load_checkpoint(task, arch_tier, dev, settings, path=extra,
                                 predictions=fingerprint)
        new = {k: v for k, v in theirs.items() if k not in done}
        for key, row in new.items():
            append_checkpoint(task, arch_tier, dev, key, row, stamp, fingerprint)
        done.update(new)
        log.info("%s/%s: %d units taken from %s", task, arch_tier, len(new), extra)
    rows = [None] * len(units)                       # keep deterministic order
    todo = []
    for index, (head, metric_name, _fn, group_key, group_value) in enumerate(units):
        key = unit_key(head, metric_name, group_key, group_value)
        if key in done:
            rows[index] = done[key]
        elif shard is None or index % shard[1] in shard[0]:
            todo.append(index)
    if done:
        log.info("%s/%s: resuming — %d of %d units already done",
                 task, arch_tier, sum(r is not None for r in rows), len(units))
    if shard is not None:
        log.info("%s/%s: shard %s/%d — %d units left in it", task, arch_tier,
                 ",".join(map(str, sorted(shard[0]))), shard[1], len(todo))

    # ---- run ---------------------------------------------------------------
    # A 10,000-iteration BCa bootstrap per unit is hours of single-core work.
    # fork lets the children share `pooled`/`per_seed` copy-on-write instead of
    # pickling them per task, which matters when the pooled frame is ~10^5 rows.
    # Without fork (Windows) each spawned worker re-plans once from disk; this
    # used to fall through to the serial loop -- one core for days (2026-11-20).
    if jobs > 1 and len(todo) > 1:
        import concurrent.futures as cf
        import multiprocessing as mp
        forking = hasattr(os, "fork")
        pool_args = ({"mp_context": mp.get_context("fork")} if forking else
                     {"mp_context": mp.get_context("spawn"),
                      "initializer": _init_spawned_worker, "initargs": (plan_args,)})
        log.info("%s/%s: %d units to compute across %d %s workers",
                 task, arch_tier, len(todo), jobs, "forked" if forking else "spawned")
        with cf.ProcessPoolExecutor(max_workers=jobs, **pool_args) as pool:
            futures = {pool.submit(compute, index): index for index in todo}
            for finished, future in enumerate(cf.as_completed(futures), start=1):
                index = futures[future]
                row = future.result()
                rows[index] = row
                head, metric_name, _fn, group_key, group_value = units[index]
                append_checkpoint(task, arch_tier, dev,
                                  unit_key(head, metric_name, group_key, group_value),
                                  row, stamp, fingerprint)
                if finished % 10 == 0 or finished == len(todo):
                    log.info("%s/%s: %d/%d units", task, arch_tier, finished, len(todo))
    else:
        for finished, index in enumerate(todo, start=1):
            rows[index] = compute(index)
            head, metric_name, _fn, group_key, group_value = units[index]
            append_checkpoint(task, arch_tier, dev,
                              unit_key(head, metric_name, group_key, group_value),
                              rows[index], stamp, fingerprint)
            if finished % 10 == 0 or finished == len(todo):
                log.info("%s/%s: %d/%d units", task, arch_tier, finished, len(todo))

    return [r for r in rows if r is not None]


def _first_or_none(frame: pd.DataFrame, column: str):
    if column not in frame.columns or frame.empty:
        return None
    value = frame[column].iloc[0]
    return None if pd.isna(value) else value


def _slice(frame: pd.DataFrame, group_key: str, group_value: Any) -> pd.DataFrame:
    if group_key == "overall":
        return frame
    return frame[frame[group_key] == group_value]


def attach_b6_tiers(frame: pd.DataFrame, dev: bool) -> pd.DataFrame:
    """B6 is a slice of B4's prediction file (§4.B.6, §7.5) -- join the tier table."""
    root = bc.TASKS_DIR / "_dev" if dev else bc.TASKS_DIR
    keys = pd.read_parquet(root / "B6_difficulty_stratified" / "eval_keys.parquet")
    keys = keys.rename(columns={"study_id": "study_id", "neg_type": "neg_type"})
    merged = frame.merge(keys[["study_id", "neg_type", "difficulty_tier"]].drop_duplicates(),
                         on=["study_id", "neg_type"], how="left", validate="many_to_one")
    merged["difficulty_tier"] = merged["difficulty_tier"].fillna("positive")
    return merged


# -----------------------------------------------------------------------------
# §7.6 calibration report + §7.4 event-count distribution
# -----------------------------------------------------------------------------
def calibration_block(task: str, arch_tier: str, per_seed: dict[int, pd.DataFrame],
                      output_dir: Path) -> dict[str, Any]:
    spec = get_task(task)
    report: dict[str, Any] = {}
    pooled = pooled_across_seeds(list(per_seed.values()))
    for head in spec.heads:
        if head.kind != "binary" or not head_present(head, pooled):
            continue
        valid = pooled[f"valid_{head.name}"].to_numpy(dtype=bool)
        truth = pooled[f"y_true_{head.name}"].to_numpy()[valid]
        raw = pooled[f"y_pred_proba_{head.name}"].to_numpy()[valid]
        entry = {"raw": cal.calibration_report(truth, raw, head=head.name)}
        calibrated_column = f"y_pred_proba_{head.name}_calibrated"
        if calibrated_column in pooled.columns:
            entry["calibrated"] = cal.calibration_report(
                truth, pooled[calibrated_column].to_numpy()[valid], head=head.name)
            entry["calibrator"] = _first_or_none(pooled, f"calibrator_{head.name}")
        for threshold in (0.05, 0.10, 0.20):
            entry.setdefault("net_benefit", {})[str(threshold)] = M.net_benefit(
                truth, raw, threshold)
        cal.save_reliability_diagram(
            entry["raw"], output_dir / f"reliability_{task}_{arch_tier}_{head.name}.png",
            f"{task} / {arch_tier} / {head.name}")
        report[head.name] = entry
    return report


def event_count_distribution(per_seed: dict[int, pd.DataFrame],
                             buckets: list[int]) -> dict[str, int]:
    pooled = pooled_across_seeds(list(per_seed.values()))
    deltas = pooled["n_pred_peaks"].to_numpy() - np.array(
        [len(v) for v in pooled["y_true_r_peaks_lead2"]])
    out: dict[str, int] = {}
    edges = sorted(buckets)
    out[f"<={edges[0]}"] = int((deltas <= edges[0]).sum())
    for lo, hi in zip(edges, edges[1:]):
        out[f"({lo},{hi}]"] = int(((deltas > lo) & (deltas <= hi)).sum())
    out[f">{edges[-1]}"] = int((deltas > edges[-1]).sum())
    return out


# -----------------------------------------------------------------------------
# §7.3 B2 -- corruption curve, AUCC, collapse threshold
# -----------------------------------------------------------------------------
def b2_corruption_grid(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The 8 x 5 grid, AUCC per family and the collapse threshold (§7.3)."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    cells = frame[(frame.metric == "macro_auprc") &
                  (frame.group_key.isin(["corruption_type", "snr_db", "overall"]))]
    return cells.reset_index(drop=True)


def b2_summary(per_seed: dict[int, pd.DataFrame], spec) -> list[dict[str, Any]]:
    """Per-(family, SNR) AUPRC plus AUCC and collapse threshold, per head."""
    pooled = pooled_across_seeds(list(per_seed.values()))
    if "corruption_type" not in pooled.columns:
        return []
    clean = pooled[pooled.get("row_role", pd.Series(dtype=str)) == "clean_reference"] \
        if "row_role" in pooled.columns else pooled.iloc[0:0]

    out: list[dict[str, Any]] = []
    for head in spec.heads:
        fns = head_metric_fns(spec, head)
        clean_value = fns["macro_auprc"](clean) if len(clean) else float("nan")
        corrupted = pooled[pooled["corruption_type"].notna()]
        for family, family_rows in corrupted.groupby("corruption_type"):
            per_snr: dict[int, float] = {}
            for snr, snr_rows in family_rows.groupby("snr_db"):
                per_snr[int(snr)] = fns["macro_auprc"](snr_rows)
            values = [v for v in per_snr.values() if np.isfinite(v)]
            collapse = None
            if np.isfinite(clean_value):
                for snr in sorted(per_snr, reverse=True):
                    if np.isfinite(per_snr[snr]) and per_snr[snr] < 0.5 * clean_value:
                        collapse = snr
                        break
            out.append({
                "head": head.name, "corruption_type": family,
                "clean_macro_auprc": clean_value,
                "per_snr": {str(k): per_snr[k] for k in sorted(per_snr, reverse=True)},
                "area_under_corruption_curve": float(np.mean(values)) if values else float("nan"),
                "collapse_threshold_snr_db": collapse,
            })
    return out


# -----------------------------------------------------------------------------
# §7.5 retrieval (secondary check)
# -----------------------------------------------------------------------------
def retrieval_eval(task: str, arch_tier: str, dev: bool, seed: int,
                   log: logging.Logger, pool_size: int = 100,
                   max_anchors: int = 500) -> dict[str, Any]:
    """Recall@1 / Recall@5 / MRR over a deterministic 100-candidate pool (§7.5).

    **Cross-modal by construction.** §7.5 asks, "given an anchor study_id and a
    modality, rank the 100-candidate pool of other-subject studies by embedding
    similarity". The query and the candidates must come from DIFFERENT
    modalities -- ranking a study's signal embedding against its own signal
    embedding scores 1.0 for every anchor and measures nothing. The query is the
    anchor's text (or image) embedding; the candidates are signal (or image)
    embeddings. A single-modality run has no retrieval to do and is skipped with
    a recorded reason.

    Pool composition: 50 same-HR-bucket + 50 different-HR-bucket non-anchor
    subjects, drawn with ``seed = 2026 + anchor_id`` so all three training seeds
    are scored on the same candidates.
    """
    import torch

    from _dataset_lib.task_dataset import TaskDataset, plan_from_config
    from _model_lib.task_models import build_model
    from _train_lib.trainer import TrainConfig

    directory = run_root(dev) / task / arch_tier / f"seed_{seed}"
    checkpoint_path = directory / "checkpoint_best.pt"
    if not checkpoint_path.exists():
        return {"status": "skipped", "reason": f"{checkpoint_path} not found"}

    snapshot = yaml.safe_load((directory / "train_config.yaml").read_text(encoding="utf-8"))
    config_dict = snapshot["model_config"]
    plan = plan_from_config(config_dict)
    spec = get_task(task)

    # query modality -> candidate modality; both must exist for this run.
    if plan.uses_text and plan.uses_signal:
        query_modality, candidate_modality = "text", "signal"
    elif plan.uses_text and plan.uses_image:
        query_modality, candidate_modality = "text", "image"
    elif plan.uses_image and plan.uses_signal:
        query_modality, candidate_modality = "image", "signal"
    else:
        return {"status": "skipped",
                "reason": "retrieval is cross-modal; this tier reads one modality only"}

    dataset = TaskDataset(task, "test", plan, dev=dev, primary_only=False)
    frame = dataset.frame
    anchors = frame[frame["y_match"] == 1].drop_duplicates("anchor_study_id").head(max_anchors)
    if anchors.empty:
        return {"status": "skipped", "reason": "no positive anchors in the test split"}

    cohort = bc.load_clean_cohort(dev=dev)[["study_id", "subject_id", "hr_bucket"]]
    bucket = dict(zip(cohort.study_id.to_numpy(), cohort.hr_bucket.to_numpy()))
    subject_of = dict(zip(cohort.study_id.to_numpy(), cohort.subject_id.to_numpy()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(spec, plan, pretrained=False,
                        head_style=config_dict.get("head_style", "auto"))
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()

    tfidf = None
    if plan.text_encoder == "tfidf":
        from _model_lib.text_encoders import TfidfTextEncoder

        blob = payload.get("tfidf_state")
        if blob is None:
            return {"status": "skipped", "reason": "checkpoint carries no fitted TF-IDF state"}
        tfidf = TfidfTextEncoder().load_state_bytes(blob)

    candidates_all = list(dict.fromkeys(frame[spec.image_id_column].tolist()))
    log.info("retrieval %s->%s: %d anchors against %d candidate studies",
             query_modality, candidate_modality, len(anchors), len(candidates_all))

    config = TrainConfig(task=task, arch_tier=arch_tier, lead_subset="none", seed=seed,
                         output_dir=directory, batch_size=32, num_workers=0, dev=dev)
    candidate_vectors = _embed_studies(model, candidate_modality, candidates_all, plan,
                                       device, config, tfidf)
    query_vectors = _embed_studies(model, query_modality,
                                   anchors["anchor_study_id"].tolist(), plan, device,
                                   config, tfidf)

    rng_base = 2026
    ranks: list[int] = []
    for raw_anchor in anchors["anchor_study_id"].to_numpy():
        anchor_id = int(raw_anchor)
        if anchor_id not in query_vectors or anchor_id not in candidate_vectors:
            continue
        anchor_subject = subject_of.get(anchor_id)
        anchor_bucket = bucket.get(anchor_id)
        others = [int(s) for s in candidates_all
                  if subject_of.get(int(s)) != anchor_subject and int(s) != anchor_id
                  and int(s) in candidate_vectors]
        same = [s for s in others if bucket.get(s) == anchor_bucket]
        different = [s for s in others if bucket.get(s) != anchor_bucket]
        rng = np.random.default_rng(rng_base + anchor_id)
        half = pool_size // 2
        picked = list(rng.choice(same, size=min(half, len(same)), replace=False))
        picked += list(rng.choice(different, size=min(pool_size - half, len(different)),
                                  replace=False))
        if not picked:
            continue
        pool = [anchor_id] + [int(p) for p in picked]
        matrix = np.stack([candidate_vectors[c] for c in pool])
        query = query_vectors[anchor_id]
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-9
        similarity = matrix @ query / norms
        ranks.append(int((similarity[1:] >= similarity[0]).sum()) + 1)

    if not ranks:
        return {"status": "skipped", "reason": "no anchor produced a usable pool"}
    ranks_array = np.array(ranks)
    return {
        "status": "ok", "query_modality": query_modality,
        "candidate_modality": candidate_modality,
        "n_anchors": int(ranks_array.size), "pool_size": pool_size,
        "recall_at_1": float((ranks_array == 1).mean()),
        "recall_at_5": float((ranks_array <= 5).mean()),
        "mrr": float((1.0 / ranks_array).mean()),
    }


def _embed_studies(model, modality: str, study_ids, plan, device, config,
                   tfidf) -> dict[int, np.ndarray]:
    """Embed each study once with the run's own encoder for ``modality``."""
    import torch

    from _dataset_lib.modality import read_modality
    from _dataset_lib.task_dataset import _decode_image, build_image_transform

    out: dict[int, np.ndarray] = {}
    unique = list(dict.fromkeys(int(s) for s in study_ids))
    transform = (build_image_transform(plan.image_h, plan.image_w, False)
                 if modality == "image" else None)

    texts: dict[int, str] = {}
    tokenizer = None
    if modality == "text":
        table = bc.report_text_series(dev=bool(getattr(config, "dev", False)))
        table = table[table.study_id.isin(unique)]
        texts = dict(zip(table.study_id.to_numpy(),
                         table.report_text.fillna("").astype(str)))
        if tfidf is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model.text_encoder.hf_id)

    def flush(chunk: list[int]) -> None:
        if not chunk:
            return
        with torch.no_grad():
            if modality == "signal":
                arrays = []
                for study_id in chunk:
                    array = np.asarray(read_modality(study_id, plan.signal_kind),
                                       dtype="float32")
                    arrays.append(array[None, :] if array.ndim == 1 else array)
                tensor = torch.from_numpy(np.stack(arrays)).to(device)
                vectors = model.signal_encoder(tensor).float().cpu().numpy()
            elif modality == "image":
                tensor = torch.stack([
                    transform(_decode_image(read_modality(s, plan.image_kind)))
                    for s in chunk]).to(device)
                vectors = model.image_encoder(tensor).float().cpu().numpy()
            else:
                batch_texts = [texts.get(s, "") for s in chunk]
                if tfidf is not None:
                    vectors = tfidf.transform(batch_texts)
                else:
                    encoded = tokenizer(batch_texts, max_length=plan.text_max_length,
                                        truncation=True, padding="max_length",
                                        return_tensors="pt")
                    vectors = model.text_encoder(
                        encoded["input_ids"].to(device),
                        encoded["attention_mask"].to(device)).float().cpu().numpy()
        for study_id, vector in zip(chunk, vectors):
            out[int(study_id)] = np.asarray(vector, dtype="float64")

    batch: list[int] = []
    for study_id in unique:
        batch.append(study_id)
        if len(batch) >= config.batch_size:
            flush(batch)
            batch = []
    flush(batch)
    return out


# -----------------------------------------------------------------------------
def write_results(task: str, rows: list[dict[str, Any]], dev: bool,
                  log: logging.Logger) -> Path:
    directory = RESULTS_DIR / "_dev" if dev else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}.csv"
    frame = pd.DataFrame(rows)
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[RESULT_COLUMNS]

    # A targeted --arch-tier run must not delete the tiers it did not evaluate.
    # Rows for the tiers just evaluated are replaced; everything else survives,
    # so the per-task CSV accumulates the full §7.1 table across invocations and
    # stays idempotent (§8.6).
    if path.exists():
        previous = pd.read_csv(path)
        if "arch_tier" in previous.columns:
            refreshed = set(frame["arch_tier"].unique())
            previous = previous[~previous["arch_tier"].isin(refreshed)]
            frame = pd.concat([previous.reindex(columns=RESULT_COLUMNS), frame],
                              ignore_index=True)
    frame = frame.sort_values(["arch_tier", "head", "metric", "group_key", "group_value"],
                              kind="mergesort").reset_index(drop=True)
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False)
    bc.atomic_replace(tmp, path)
    log.info("wrote %d rows -> %s", len(frame), path.relative_to(bc.PROJECT_ROOT))
    return path


def merge_extras(previous: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """`previous` with each (section, arch_tier) entry of `new` replacing its own.

    Extras are keyed section -> arch tier -> payload. The campaign evaluates one
    tier per process, and the file used to be rewritten from that one tier, so
    every `<task>_extras.json` held only the last tier evaluated: the calibration
    blocks of all the others were lost (found 2026-11-19, A1/A5/B4 in R2 each
    held `image_resnet50_12lead_scanlike` only). Same rule as `write_results`:
    the tiers just evaluated are replaced, every other tier survives.
    """
    merged = {section: dict(tiers) if isinstance(tiers, dict) else tiers
              for section, tiers in previous.items()}
    for section, tiers in new.items():
        if isinstance(tiers, dict) and isinstance(merged.get(section), dict):
            merged[section].update(tiers)
        else:
            merged[section] = tiers
    return merged


def write_extras(task: str, extras: dict[str, Any], dev: bool,
                 log: logging.Logger) -> Path:
    directory = RESULTS_DIR / "_dev" if dev else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}_extras.json"
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            # Refuse rather than silently drop every other tier's block again.
            raise SystemExit(f"{path} is unreadable ({error}); fix or move it first")
    merged = merge_extras(previous, extras)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
    bc.atomic_replace(tmp, path)
    log.info("wrote %s (%s)", path.relative_to(bc.PROJECT_ROOT),
             ", ".join(f"{s}: {len(t) if isinstance(t, dict) else 1}"
                       for s, t in merged.items()))
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--arch-tier", default=None,
                        help="default: every arch tier with predictions on disk")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("-j", "--jobs", type=int, default=0,
                        help="worker processes for the per-unit bootstrap "
                             "(0 = use the cores Slurm actually gave this job)")
    parser.add_argument("--allow-identical-tiers", action="store_true",
                        help="write results even when two arch tiers produce "
                             "bit-identical metrics (normally a wiring bug)")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--bootstrap-n", type=int, default=0,
                        help="override n_iter (smoke tests only; §6.7 locks 10,000)")
    parser.add_argument("--retrieval", action="store_true",
                        help="also run the §7.5 retrieval check (needs checkpoint_best)")
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--extras-only", action="store_true",
                        help="recompute only <task>_extras.json (calibration, "
                             "event counts, B2 summary) for the given tiers and "
                             "merge it in; no bootstrap, CSV untouched. Backfills "
                             "the blocks the old overwrite lost")
    # No commas in the syntax: `sbatch --export=ALL,EVAL_ARGS=...` splits on
    # them, and `--shard 0,1,2,3/9` reached the job as `--shard 0`.
    parser.add_argument("--shard", default=None, metavar="A-B/N",
                        help="compute only the units whose index mod N is in "
                             "A..B (or a single K), checkpoint them, and stop "
                             "without writing results -- splits one eval "
                             "across two accounts")
    parser.add_argument("--extra-checkpoint", type=Path, action="append", default=[],
                        help="another machine's checkpoint file for this "
                             "(task, tier); its units count as done (read-only)")
    args = parser.parse_args(argv)
    if args.shard:
        try:
            keep, total = args.shard.split("/")
            low, _, high = keep.partition("-")
            args.shard = (set(range(int(low), int(high or low) + 1)), int(total))
        except ValueError:
            parser.error(f"--shard wants A-B/N or K/N, got {args.shard!r}")
        if not args.shard[0] <= set(range(args.shard[1])):
            parser.error("--shard: every K must be in 0..N-1")
    return args


def previously_written_rows(task: str, dev: bool,
                           exclude_tiers: set[str]) -> list[dict[str, Any]]:
    """Headline rows for OTHER tiers of this task, from the accumulated CSV.

    Returns [] when the file is absent or unreadable -- a missing history must
    never block an evaluation, it just means there is nothing to compare with
    yet.
    """
    path = (RESULTS_DIR / "_dev" if dev else RESULTS_DIR) / f"{task}.csv"
    if not path.exists():
        return []
    try:
        frame = pd.read_csv(path)
    except Exception:
        return []
    if "arch_tier" not in frame.columns:
        return []
    frame = frame[~frame["arch_tier"].isin(exclude_tiers)]
    return frame.to_dict("records")


def identical_tier_check(rows: list[dict[str, Any]], log) -> list[tuple[str, str]]:
    """Refuse to believe that two different architectures scored identically.

    On 2026-08-31 every `text_tfidf` run in campaign 1 turned out to have
    trained BioClinicalBERT: the configs name encoder classes
    (`TfidfTextEncoder`), the modality plan lower-cased that to
    `"tfidftextencoder"`, and the model builder read "anything that is not
    exactly 'tfidf'" as "use BERT". Nothing raised. Checksums passed, the audits
    passed, the smoke test passed, and each run wrote a `train_config.yaml` that
    said `encoder: TfidfTextEncoder`. A day and a half of GPU time produced a
    duplicate of the BERT arm labelled as the baseline it was supposed to be
    compared against.

    The ONLY thing that gave it away was two tiers agreeing to four decimals.
    So that comparison is now a gate rather than an observation: two distinct
    arch tiers producing bit-identical metrics across every head and metric is
    not a result, it is a wiring bug. `--allow-identical-tiers` exists for the
    genuinely degenerate case (a task where two tiers really are the same
    computation), and it has to be typed deliberately.
    """
    by_tier: dict[str, dict[tuple, float]] = {}
    for row in rows:
        if row.get("group_key") not in (None, "", "overall"):
            continue                       # compare headline numbers, not subgroups
        key = (row["head"], row["metric"])
        value = row.get("value_mean")
        if value is None:
            continue
        by_tier.setdefault(row["arch_tier"], {})[key] = float(value)

    collisions: list[tuple[str, str]] = []
    tiers = sorted(by_tier)
    for i, left in enumerate(tiers):
        for right in tiers[i + 1:]:
            shared = set(by_tier[left]) & set(by_tier[right])
            if len(shared) < 2:
                continue                   # too little overlap to mean anything
            if all(by_tier[left][k] == by_tier[right][k] for k in shared):
                collisions.append((left, right))
                log.error(
                    "IDENTICAL METRICS: arch tiers %r and %r agree exactly on all "
                    "%d headline metrics. Two different architectures do not do "
                    "that. Check that each tier builds the encoder its config "
                    "names -- this is exactly how the 2026-08-31 tf-idf/BERT "
                    "collision looked. Override with --allow-identical-tiers "
                    "only if they are genuinely the same computation.",
                    left, right, len(shared))
    return collisions


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = get_task(args.task)
    log = bc.setup_logging(f"31_eval_{args.task}", stage="P2.9")

    eval_config = load_eval_config(args.task)
    log.info("eval config: default.yaml + %s", eval_config.get("task_specific_file", "(none)"))

    tiers = [args.arch_tier] if args.arch_tier else discover_arch_tiers(args.task, args.dev)
    if not tiers:
        log.error("no arch tier with test predictions under %s",
                  run_root(args.dev) / args.task)
        return 1

    rows: list[dict[str, Any]] = []
    extras: dict[str, Any] = {}
    for arch_tier in tiers:
        if not args.extras_only:
            rows += evaluate_arch(args.task, arch_tier, args.dev, args.seeds, eval_config,
                                  log, bootstrap_override=args.bootstrap_n or None,
                                  jobs=resolve_jobs(args.jobs), shard=args.shard,
                                  extra_checkpoints=args.extra_checkpoint)
        if args.shard:
            # Partial rows must never reach the CSV: the run without --shard
            # (given this file via --extra-checkpoint) writes the results.
            log.info("%s/%s: shard %s done -- checkpoint at %s, no results written",
                     args.task, arch_tier, args.shard,
                     checkpoint_path(args.task, arch_tier, args.dev))
            continue

        prediction_paths = find_seed_predictions(args.task, arch_tier, args.dev, args.seeds)
        per_seed = {s: pd.read_parquet(p) for s, p in prediction_paths.items()}
        if not per_seed:
            continue
        output_dir = FIGURES_DIR / ("supplementary" if args.dev else "main")

        if not args.no_calibration and any(h.kind == "binary" for h in spec.heads):
            extras.setdefault("calibration", {})[arch_tier] = calibration_block(
                args.task, arch_tier, per_seed, output_dir)
        if args.task == "A4_event_localization":
            buckets = eval_config["task_specific"]["event_count_distribution"]["buckets"]
            extras.setdefault("event_count_distribution", {})[arch_tier] = \
                event_count_distribution(per_seed, buckets)
        if args.task == "B2_noise_robustness":
            extras.setdefault("b2_corruption", {})[arch_tier] = b2_summary(per_seed, spec)
        if args.retrieval and args.task in ("A5_cross_modal_verification",
                                            "B4_cross_modal_verification"):
            for seed in sorted(per_seed):
                extras.setdefault("retrieval", {}).setdefault(arch_tier, {})[str(seed)] = \
                    retrieval_eval(args.task, arch_tier, args.dev, seed, log)

    if args.shard:
        return 0
    if args.extras_only:
        if not extras:
            log.error("--extras-only: nothing to write for %s", ", ".join(tiers))
            return 1
        write_extras(args.task, extras, args.dev, log)
        return 0
    if not rows:
        log.error("no results produced")
        return 1

    # The campaign runs `31_eval.py --task X --arch-tier Y`, one tier per
    # process, so `rows` holds a SINGLE tier and a cross-tier comparison inside
    # it can never fire -- which would have made this gate useless exactly where
    # it is needed. `write_results` accumulates the per-task CSV across
    # invocations, so the previously evaluated tiers are on disk: compare
    # against those too.
    identical = identical_tier_check(rows + previously_written_rows(args.task, args.dev,
                                                                    {r["arch_tier"] for r in rows}),
                                     log)
    if identical and not args.allow_identical_tiers:
        log.error("refusing to write results -- see the tier collision above")
        return 1

    write_results(args.task, rows, args.dev, log)
    for arch_tier in tiers:
        clear_checkpoint(args.task, arch_tier, args.dev)

    if extras:
        write_extras(args.task, extras, args.dev, log)

    headline = [r for r in rows if r["group_key"] == "overall"
                and r["metric"] in ("auprc", "macro_auprc", "r_peak_f1", "mIoU")]
    for row in headline[:12]:
        log.info("%-28s %-12s %-22s %s=%.4f +/- %.4f  CI[%.4f, %.4f] (%s)",
                 row["arch_tier"], row["head"][:12], row["metric"], "value",
                 row["value_mean"], row["value_std"], row["ci_low"], row["ci_high"],
                 row["ci_method"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
