"""December 29 IPT trajectory-plane classification entry.

Usage
-----
    .\\.venv\\Scripts\\python.exe notebooks/scripts/chFusion_ipt_trajectory_plane.py --config config/scenarios/ipt_trajectory_plane_20261229.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
    }
)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ble_analysis.ipt_batch import json_ready  # noqa: E402
from ble_analysis.ipt_trajectory_plane import (  # noqa: E402
    ACTION_ORDER,
    REJECT,
    SEEDS,
    build_tasks,
    cnn_apply_transform,
    dtw_predict,
    extract_trial_features,
    fit_predict_sklearn,
    flatten_rep,
    freeze_trials,
    load_scenario,
    majority_predict,
    methods_for_stage,
    run_self_checks,
    score_detailed,
    t_nn_predict,
    train_cnn,
    train_standardize,
    trial_doppler,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

PREFIX = "ipt_trajectory_plane"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config" / "scenarios" / "ipt_trajectory_plane_20261229.json"))
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--skip-phase2", action="store_true")
    return p.parse_args()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    keys = list(fieldnames or [])
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["note"])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def env_report() -> dict:
    import sklearn
    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "executable": sys.executable,
        "python": sys.version,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
    }


def save_features_npz(path: Path, features: list[dict], extras: list[dict]) -> None:
    payload = {
        "trial_id": np.array([f["trial_id"] for f in features]),
        "file_id": np.array([f["file_id"] for f in features]),
        "gesture": np.array([f["gesture"] for f in features]),
        "plane": np.array([f["plane"] for f in features]),
        "repeat_index": np.array([f["repeat_index"] for f in features], dtype=int),
        "duration_s": np.array([f["duration_s"] for f in features], dtype=float),
        "feat_a": np.stack([f["feat_a"] for f in features], axis=0),
        "prog_iq": np.stack([f["prog_iq"] for f in features], axis=0),
        "prog_amp": np.stack([f["prog_amp"] for f in features], axis=0),
        "prog_count": np.stack([f["prog_count"] for f in features], axis=0),
        "real_iq": np.stack([f["real_iq"] for f in features], axis=0),
        "ref_center_real": np.stack([f["ref_center"].real for f in features], axis=0),
        "ref_center_imag": np.stack([f["ref_center"].imag for f in features], axis=0),
        "field_note": np.array(
            [
                "M is per-trial per-tone demeaned complex IQ",
                "prog_iq shape = trial x 20 x 72 x 2",
                "progress bins use floor(20*u) on device-time marks",
                "missing bins stay NaN; no interpolation",
            ]
        ),
    }
    if features and "doppler" in features[0]:
        payload["doppler"] = np.stack([f["doppler"] for f in features], axis=0)
    if extras:
        payload["extra_trial_id"] = np.array([f["trial_id"] for f in extras])
    np.savez_compressed(path, **payload)


def method_applicable(feat: dict, input_name: str) -> tuple[bool, str | None]:
    if input_name in {"majority", "T", "repeat", "sample"}:
        return True, None
    if not feat.get("signal_ok", False) and input_name not in {"doppler"}:
        return False, "no_signal_support"
    if input_name == "real_iq" and not feat.get("real_axis_applicable", False):
        return False, "real_axis_exceeds_5s"
    if input_name == "doppler" and not feat.get("doppler_ok", False):
        return False, "no_valid_doppler_window"
    return True, None


def evaluate_one(
    task: dict,
    feats: dict[str, dict],
    spec: dict,
    seed: int | None,
) -> tuple[list[dict], dict]:
    train = [feats[i] for i in task["train_ids"]]
    val = [feats[i] for i in task["val_ids"]]
    classes = list(task["classes"])
    y_train = [f["gesture"] for f in train]
    y_val = [f["gesture"] for f in val]
    input_name = spec["input"]
    clf = spec["classifier"]
    preds: list[str | None] = []
    reasons: list[str | None] = []
    extra = {}

    train_ok = []
    for f in train:
        ok, reason = method_applicable(f, input_name if clf != "majority" else "majority")
        if clf == "majority":
            ok, reason = True, None
        train_ok.append(ok)
    val_flags = []
    for f in val:
        ok, reason = method_applicable(f, input_name if clf != "majority" else "majority")
        if clf == "majority":
            ok, reason = True, None
        val_flags.append((ok, reason))

    usable_train = [f for f, ok in zip(train, train_ok) if ok]
    if clf != "majority" and (len(usable_train) == 0 or len({f["gesture"] for f in usable_train}) < len(classes)):
        for f, (ok, reason) in zip(val, val_flags):
            preds.append(None)
            reasons.append(reason or "train_incomplete")
        scores = score_detailed(y_val, preds, classes)
        rows = _pred_rows(task, spec, seed, val, y_val, preds, reasons)
        return rows, {"scores": scores, "blocked": True, "reason": "train_incomplete_or_missing_class", **extra}

    if clf == "majority":
        raw_pred = majority_predict(y_train, len(val), classes)
        preds = raw_pred
        reasons = [None] * len(val)
    elif clf == "t_nn":
        t_train = np.array([f["duration_s"] for f in train], dtype=float)
        keys = [f["trial_id"] for f in train]
        t_val = np.array([f["duration_s"] for f in val], dtype=float)
        raw_pred = t_nn_predict(t_train, y_train, keys, t_val)
        for i, (ok, reason) in enumerate(val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
            else:
                preds.append(raw_pred[i])
                reasons.append(None)
    elif clf == "dtw":
        kind = {"C_iq": "progress_iq", "C_amp": "progress_amp", "variable_iq": "variable_iq"}[input_name]
        gallery = usable_train
        for f, (ok, reason) in zip(val, val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
                continue
            rec = dtw_predict(f, gallery, kind)
            preds.append(rec["pred"])
            reasons.append(rec["reason"])
    elif clf in {"linear_svm", "rbf_svm", "rf"}:
        x_train = np.stack([flatten_rep(f, input_name) for f in usable_train], axis=0)
        y_fit = [f["gesture"] for f in usable_train]
        x_val = np.stack([flatten_rep(f, input_name) for f in val], axis=0)
        xtr, xva, info = train_standardize(x_train, x_val)
        extra["n_features_kept"] = int(xtr.shape[1])
        extra["n_features_raw"] = int(x_train.shape[1])
        raw_pred = fit_predict_sklearn(xtr, y_fit, xva, clf, seed, classes)
        for i, (ok, reason) in enumerate(val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
            else:
                preds.append(raw_pred[i])
                reasons.append(None)
    elif clf in {"cnn1d", "cnn2d"}:
        x_train = np.stack([flatten_rep(f, input_name) for f in usable_train], axis=0)
        y_fit = [f["gesture"] for f in usable_train]
        x_val = np.stack([flatten_rep(f, input_name) for f in val], axis=0)
        xtr, xva, info = cnn_apply_transform(x_train, x_val)
        if clf == "cnn1d":
            if input_name == "C_iq":
                xtr_m = xtr.reshape(-1, 20, 144).transpose(0, 2, 1)
                xva_m = xva.reshape(-1, 20, 144).transpose(0, 2, 1)
            else:
                xtr_m = xtr.reshape(-1, 20, 72).transpose(0, 2, 1)
                xva_m = xva.reshape(-1, 20, 72).transpose(0, 2, 1)
            rec = train_cnn(xtr_m, y_fit, xva_m, y_val, classes, int(seed), "cnn1d")
        else:
            rec = train_cnn(xtr.reshape(-1, 9, 10), y_fit, xva.reshape(-1, 9, 10), y_val, classes, int(seed), "cnn2d")
        extra.update(
            {
                "train_acc": rec["train_acc"],
                "val_acc_model": rec["val_acc"],
                "n_params": rec["n_params"],
                "device": rec["device"],
                "final_train_loss": rec["losses"][-1] if rec["losses"] else None,
                "overfit_flag": rec["overfit_flag"],
                "losses": rec["losses"],
            }
        )
        raw_pred = rec["val_pred"]
        for i, (ok, reason) in enumerate(val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
            else:
                preds.append(raw_pred[i])
                reasons.append(None)
    else:
        raise ValueError(clf)

    scores = score_detailed(y_val, preds, classes)
    rows = _pred_rows(task, spec, seed, val, y_val, preds, reasons)
    summary = {
        "task_id": task["task_id"],
        "task_family": task["task_family"],
        "plane": task["plane"],
        "split_id": task["split_id"],
        "is_main": task["is_main"],
        "input": input_name,
        "classifier": clf,
        "seed": seed,
        "n_train": task["n_train"],
        "n_val": task["n_val"],
        "n_train_used": len(usable_train) if clf != "majority" else len(train),
        "blocked": False,
        "scores": scores,
        **extra,
    }
    return rows, summary


def _pred_rows(task, spec, seed, val, y_val, preds, reasons) -> list[dict]:
    rows = []
    for feat, yt, yp, reason in zip(val, y_val, preds, reasons):
        rows.append(
            {
                "task_id": task["task_id"],
                "task_family": task["task_family"],
                "plane": task["plane"],
                "split_id": task["split_id"],
                "is_main": task["is_main"],
                "input": spec["input"],
                "classifier": spec["classifier"],
                "seed": "" if seed is None else seed,
                "trial_id": feat["trial_id"],
                "file_id": feat["file_id"],
                "gesture": yt,
                "repeat_index": feat["repeat_index"],
                "y_true": yt,
                "y_pred": REJECT if yp is None else yp,
                "reject": yp is None,
                "reject_reason": reason or "",
                "duration_s": feat["duration_s"],
            }
        )
    return rows


def recompute_from_predictions(pred_rows: list[dict], tasks: list[dict]) -> list[dict]:
    task_map = {t["task_id"]: t for t in tasks}
    groups: dict[tuple, list[dict]] = {}
    for row in pred_rows:
        key = (row["task_id"], row["input"], row["classifier"], str(row["seed"]))
        groups.setdefault(key, []).append(row)
    out = []
    for key, rows in groups.items():
        task = task_map[key[0]]
        y_true = [r["y_true"] for r in rows]
        y_pred = [None if str(r["reject"]).lower() in {"true", "1"} or r["y_pred"] == REJECT else r["y_pred"] for r in rows]
        scores = score_detailed(y_true, y_pred, list(task["classes"]))
        out.append(
            {
                "task_id": key[0],
                "input": key[1],
                "classifier": key[2],
                "seed": key[3],
                "macro_f1": scores["macro_f1"],
                "accuracy": scores["accuracy"],
                "n": scores["n"],
                "n_correct": scores["n_correct"],
                "n_reject": scores["n_reject"],
            }
        )
    return out


def paired_rows(summaries: list[dict]) -> list[dict]:
    index = {}
    for s in summaries:
        if s.get("blocked"):
            continue
        key = (s["task_id"], s["input"], s["classifier"], s["seed"])
        index[key] = s
    rows = []
    # Plane deltas for the same split / method.
    families = {}
    for s in summaries:
        if s.get("blocked") or s["task_family"] != "plane_in_4class":
            continue
        families.setdefault((s["split_id"], s["input"], s["classifier"], s["seed"]), {})[s["plane"]] = s
    for key, planes in families.items():
        if "水平" in planes and "垂直" in planes:
            d = planes["水平"]["scores"]["macro_f1"] - planes["垂直"]["scores"]["macro_f1"]
            rows.append(
                {
                    "kind": "plane_delta",
                    "split_id": key[0],
                    "input": key[1],
                    "classifier": key[2],
                    "seed": key[3],
                    "f1_horizontal": planes["水平"]["scores"]["macro_f1"],
                    "f1_vertical": planes["垂直"]["scores"]["macro_f1"],
                    "delta": d,
                }
            )
    # Duration increment and real-vs-progress on linear SVM.
    by_task = {}
    for s in summaries:
        if s.get("blocked"):
            continue
        by_task.setdefault((s["task_id"], s["classifier"], s["seed"]), {})[s["input"]] = s
    for key, inputs in by_task.items():
        if key[1] != "linear_svm":
            continue
        if "A_T" in inputs and "A" in inputs:
            rows.append(
                {
                    "kind": "add_T_minus_A",
                    "task_id": key[0],
                    "delta": inputs["A_T"]["scores"]["macro_f1"] - inputs["A"]["scores"]["macro_f1"],
                }
            )
        if "C_iq_T" in inputs and "C_iq" in inputs:
            rows.append(
                {
                    "kind": "add_T_minus_C",
                    "task_id": key[0],
                    "delta": inputs["C_iq_T"]["scores"]["macro_f1"] - inputs["C_iq"]["scores"]["macro_f1"],
                }
            )
        if "real_iq" in inputs and "C_iq" in inputs:
            rows.append(
                {
                    "kind": "real_minus_progress",
                    "task_id": key[0],
                    "delta": inputs["real_iq"]["scores"]["macro_f1"] - inputs["C_iq"]["scores"]["macro_f1"],
                }
            )
        if "C_iq" in inputs and "T" in inputs:
            rows.append(
                {
                    "kind": "C_minus_T_only",
                    "task_id": key[0],
                    "delta": inputs["C_iq"]["scores"]["macro_f1"] - inputs["T"]["scores"]["macro_f1"],
                }
            )
    return rows


def plot_all(features: list[dict], extras: list[dict], summaries: list[dict], paired: list[dict], fig_dir: Path) -> list[str]:
    paths = []
    # Duration and missing.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for plane, marker in (("水平", "o"), ("垂直", "s")):
        xs, ys, ms = [], [], []
        for f in features + extras:
            if f["plane"] != plane:
                continue
            xs.append(f["repeat_index"] + (0 if plane == "水平" else 0.15))
            ys.append(f["duration_s"])
            ms.append(f["missing_ratio"])
        axes[0].scatter(xs, ys, marker=marker, label=plane, alpha=0.85)
        axes[1].scatter(xs, ms, marker=marker, label=plane, alpha=0.85)
    axes[0].set_title("逐次标记时长")
    axes[0].set_xlabel("文件内序号")
    axes[0].set_ylabel("时长 / s")
    axes[1].set_title("逐次缺测比例")
    axes[1].set_xlabel("文件内序号")
    axes[1].set_ylabel("缺测比例")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_duration_missing.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    # Same-scale real and progress curves: mean |M| over tones, first model trial of each file.
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6), sharey=True)
    shown = []
    for f in features:
        if f["repeat_index"] != 1:
            continue
        shown.append(f)
    shown = shown[:8]
    for ax, f in zip(axes.ravel(), shown):
        amp = np.nanmean(f["prog_amp"], axis=1)
        ax.plot(np.linspace(0.025, 0.975, 20), amp, label="进度")
        ax.set_title(f"{f['gesture'][:4]}·{f['plane']}")
        ax.set_xlabel("进度")
    axes[0, 0].set_ylabel("跨频点平均 |M|")
    fig.suptitle("各文件第 1 次：20 格进度幅值")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_time_progress_curves.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    # Main confusion for C_iq linear SVM.
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, plane in zip(axes, ("水平", "垂直")):
        hit = [
            s
            for s in summaries
            if s["task_family"] == "plane_in_4class"
            and s["plane"] == plane
            and s["is_main"]
            and s["input"] == "C_iq"
            and s["classifier"] == "linear_svm"
            and not s.get("blocked")
        ]
        if not hit:
            ax.set_title(f"{plane} 主划分缺结果")
            continue
        cm = hit[0]["scores"]["confusion"]
        labels = list(ACTION_ORDER) + [REJECT]
        mat = np.array([[cm[r].get(c, 0) for c in labels] for r in ACTION_ORDER], dtype=float)
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(ACTION_ORDER)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(ACTION_ORDER)
        ax.set_title(f"{plane} 主划分 C+线性SVM")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, int(mat[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_main_confusion.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    # Ten-fold delta for C_iq linear SVM.
    deltas = [
        r
        for r in paired
        if r.get("kind") == "plane_delta" and r.get("input") == "C_iq" and r.get("classifier") == "linear_svm"
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    if deltas:
        xs = np.arange(len(deltas))
        ax.bar(xs, [r["delta"] for r in deltas])
        ax.set_xticks(xs)
        ax.set_xticklabels([r["split_id"] for r in deltas], rotation=40, ha="right")
        ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("水平 macro-F1 − 垂直 macro-F1")
    ax.set_title("进度 I/Q 线性 SVM 的十折平面差值")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_tenfold_delta.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    # Direction duration.
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    positions = []
    labels = []
    data = []
    i = 1
    for gesture in ACTION_ORDER:
        for plane in ("水平", "垂直"):
            vals = [f["duration_s"] for f in features if f["gesture"] == gesture and f["plane"] == plane]
            data.append(vals)
            positions.append(i)
            labels.append(f"{gesture[:4]}\n{plane}")
            i += 1
    ax.boxplot(data, positions=positions)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("标记时长 / s")
    ax.set_title("各平面方向对的标记时长")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_direction_duration.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    # Cross-plane.
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = []
    vals = []
    for task_id, lab in (("cross_Htrain_Vval", "水平训→垂直验"), ("cross_Vtrain_Hval", "垂直训→水平验")):
        hit = [
            s
            for s in summaries
            if s["task_id"] == task_id and s["input"] == "C_iq" and s["classifier"] == "linear_svm" and not s.get("blocked")
        ]
        labels.append(lab)
        vals.append(hit[0]["scores"]["macro_f1"] if hit else np.nan)
    ax.bar(labels, vals)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.set_title("跨平面四分类：进度 I/Q 线性 SVM")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_cross_plane.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))
    return paths


def main() -> None:
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    report_dir = Path(dirs["reports_dir"])
    fig_dir = Path(dirs["figures_dir"])
    cfg = load_scenario(Path(args.config))
    checks = run_self_checks()
    frozen = freeze_trials(cfg)
    sixth = [r for r in frozen["event_rows"] if r["file_id"] == "233010" and r["repeat_index"] == 6]
    checks["sixth_pair_isolated"] = {
        "pass": bool(sixth) and (not sixth[0]["use_for_model"]) and frozen["n_model_trials"] == 40,
        "n_model_trials": frozen["n_model_trials"],
        "n_event_pairs": frozen["n_event_pairs"],
    }
    checks["pass"] = bool(checks.get("pass")) and checks["sixth_pair_isolated"]["pass"]

    features = [extract_trial_features(t) for t in frozen["trials"]]
    extra_feats = [extract_trial_features(t) for t in frozen["extra_trials"]]
    doppler_check = checks.get("doppler_self_check") or {}
    phase2_ok = bool(doppler_check.get("pass")) and not args.skip_phase2
    doppler_rows = []
    if phase2_ok:
        for trial, feat in zip(frozen["trials"], features):
            d = trial_doppler(trial, feat)
            feat["doppler"] = d["doppler"]
            feat["doppler_ok"] = bool(d["signal_ok"])
            feat["signal_ok"] = bool(feat["signal_ok"])
            doppler_rows.append(
                {
                    "trial_id": feat["trial_id"],
                    "n_candidate_windows": d["n_candidate_windows"],
                    "n_valid_windows": d["n_valid_windows"],
                    "n_valid_tone_windows": d["n_valid_tone_windows"],
                    "nyquist_session": d["nyquist_session"],
                    "doppler_ok": d["signal_ok"],
                }
            )
    else:
        for feat in features:
            feat["doppler_ok"] = False

    feat_map = {f["trial_id"]: f for f in features}
    tasks = build_tasks(features)
    methods = methods_for_stage("phase1")
    if phase2_ok:
        methods = methods + [m for m in methods_for_stage("phase2") if m["family"] == "doppler"]
    if args.skip_cnn:
        methods = [m for m in methods if m["classifier"] not in {"cnn1d", "cnn2d"}]

    pred_rows = []
    summaries = []
    for task in tasks:
        for spec in methods:
            for seed in spec["seeds"]:
                rows, summary = evaluate_one(task, feat_map, spec, seed)
                pred_rows.extend(rows)
                summaries.append(summary)
                print(
                    f"{task['task_id']} {spec['input']} {spec['classifier']} seed={seed} "
                    f"F1={summary['scores']['macro_f1']}",
                    flush=True,
                )

    events_path = report_dir / f"{PREFIX}_events.csv"
    coverage_path = report_dir / f"{PREFIX}_coverage.csv"
    splits_path = report_dir / f"{PREFIX}_splits.csv"
    pred_path = report_dir / f"{PREFIX}_predictions.csv"
    paired_path = report_dir / f"{PREFIX}_paired.csv"
    npz_path = report_dir / f"{PREFIX}_features.npz"
    json_path = report_dir / f"{PREFIX}_results.json"

    write_csv(events_path, [{k: v for k, v in r.items() if k != "raw"} for r in frozen["event_rows"]])
    coverage_rows = [f["coverage"] for f in features + extra_feats]
    write_csv(coverage_path, coverage_rows)
    split_rows = []
    for task in tasks:
        for tid in task["train_ids"]:
            split_rows.append({**{k: task[k] for k in ("task_id", "task_family", "plane", "split_id", "is_main")}, "trial_id": tid, "role": "train"})
        for tid in task["val_ids"]:
            split_rows.append({**{k: task[k] for k in ("task_id", "task_family", "plane", "split_id", "is_main")}, "trial_id": tid, "role": "val"})
    write_csv(splits_path, split_rows)
    write_csv(pred_path, pred_rows)
    paired = paired_rows(summaries)
    write_csv(paired_path, paired)
    save_features_npz(npz_path, features, extra_feats)

    reload_pred = read_csv(pred_path)
    recomputed = recompute_from_predictions(reload_pred, tasks)
    reload_ok = True
    rec_index = {(r["task_id"], r["input"], r["classifier"], r["seed"]): r for r in recomputed}
    for s in summaries:
        key = (s["task_id"], s["input"], s["classifier"], "" if s["seed"] is None else str(s["seed"]))
        got = rec_index.get(key)
        if got is None or abs(float(got["macro_f1"]) - float(s["scores"]["macro_f1"])) > 1e-12:
            reload_ok = False
            break

    fig_paths = plot_all(features, extra_feats, summaries, paired, fig_dir)
    results = {
        "config": str(Path(args.config).as_posix()),
        "command": " ".join(sys.argv),
        "env": env_report(),
        "self_checks": checks,
        "files": frozen["files"],
        "anomalies": frozen["anomalies"],
        "n_model_trials": frozen["n_model_trials"],
        "n_event_pairs": frozen["n_event_pairs"],
        "phase2_ok": phase2_ok,
        "doppler_coverage": doppler_rows,
        "n_tasks": len(tasks),
        "n_summaries": len(summaries),
        "reload_ok": reload_ok,
        "summaries": summaries,
        "paired": paired,
        "figures": fig_paths,
        "outputs": {
            "events": str(events_path),
            "coverage": str(coverage_path),
            "splits": str(splits_path),
            "predictions": str(pred_path),
            "paired": str(paired_path),
            "features": str(npz_path),
        },
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("wrote", json_path)
    print("reload_ok", reload_ok, "phase2_ok", phase2_ok, "self_check", checks.get("pass"))


if __name__ == "__main__":
    main()
