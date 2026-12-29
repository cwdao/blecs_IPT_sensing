"""Fifteen-class IPT gesture pilot entry.

Usage
-----
    $env:USERPROFILE\\.conda\\envs\\blecs_ipt_next\\python.exe notebooks/scripts/chFusion_ipt_eleven_pilot.py --config config/scenarios/ipt_eleven_pilot.json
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
from ble_analysis.ipt_eleven_pilot import (  # noqa: E402
    PREFIX,
    REJECT,
    build_tasks,
    common_support_retrain,
    compare_old_npz,
    correct_previous_round,
    evaluate_one,
    extract_trial_features,
    flatten_rep,
    freeze_trials,
    load_pilot_config,
    methods_for_pilot,
    paired_and_diagnostics,
    precompute_dtw_cache,
    recompute_from_predictions,
    run_self_checks,
    trial_doppler_windows,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config" / "scenarios" / "ipt_eleven_pilot.json"))
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--self-check-only", action="store_true")
    p.add_argument("--correct-previous", action="store_true")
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


def save_features_npz(path: Path, features: list[dict], extras: list[dict], window_rows: list[dict]) -> None:
    payload = {
        "trial_id": np.array([f["trial_id"] for f in features]),
        "old_trial_id": np.array([f["old_trial_id"] for f in features]),
        "file_id": np.array([f["file_id"] for f in features]),
        "date": np.array([f["date"] for f in features]),
        "class_label": np.array([f["class_label"] for f in features]),
        "gesture": np.array([f["gesture"] for f in features]),
        "plane": np.array([f["plane"] for f in features]),
        "repeat_index": np.array([f["repeat_index"] for f in features], dtype=int),
        "duration_s": np.array([f["duration_s"] for f in features], dtype=float),
        "feat_a": np.stack([f["feat_a"] for f in features], axis=0),
        "prog_iq": np.stack([f["prog_iq"] for f in features], axis=0),
        "prog_amp": np.stack([f["prog_amp"] for f in features], axis=0),
        "prog_count": np.stack([f["prog_count"] for f in features], axis=0),
        "prog80_iq": np.stack([f["prog80_iq"] for f in features], axis=0),
        "real_iq": np.stack([f["real_iq"] for f in features], axis=0),
        "h_iq": np.stack([f["h_iq"] for f in features], axis=0),
        "doppler": np.stack([f["doppler"] for f in features], axis=0),
        "prog_mask": np.stack([f["prog_mask"] for f in features], axis=0),
        "real_mask": np.stack([f["real_mask"] for f in features], axis=0),
        "ref_center_real": np.stack([f["ref_center"].real for f in features], axis=0),
        "ref_center_imag": np.stack([f["ref_center"].imag for f in features], axis=0),
        "field_note": np.array(
            [
                "15-class labels: Dec 23 original names; Dec 29 gesture|plane",
                "default progress bins = 20; real axis = 80 x 0.25 s covering 20 s",
                "missing bins stay NaN; no interpolation",
            ]
        ),
    }
    if extras:
        payload["extra_trial_id"] = np.array([f["trial_id"] for f in extras])
    if window_rows:
        payload["doppler_window_trial_id"] = np.array([r["trial_id"] for r in window_rows])
        payload["doppler_window_index"] = np.array([r["window_index"] for r in window_rows], dtype=int)
        payload["doppler_window_valid"] = np.array([r["valid"] for r in window_rows], dtype=bool)
    np.savez_compressed(path, **payload)


def plot_all(features: list[dict], summaries: list[dict], cfg: dict, fig_dir: Path) -> list[str]:
    paths = []
    class_order = list(cfg["class_order"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    data_t = [[f["duration_s"] for f in features if f["class_label"] == c] for c in class_order]
    data_m = [[f["missing_ratio"] for f in features if f["class_label"] == c] for c in class_order]
    axes[0].boxplot(data_t, vert=True)
    axes[1].boxplot(data_m, vert=True)
    short = [c.replace("｜", "\n") for c in class_order]
    for ax, title, ylab in (
        (axes[0], "逐类标记时长", "时长 / s"),
        (axes[1], "逐类缺测比例", "缺测比例"),
    ):
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xticks(range(1, len(class_order) + 1))
        ax.set_xticklabels(short, rotation=75, ha="right")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_duration_coverage.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    main = [
        s
        for s in summaries
        if s.get("is_main") and s["input"] == "C_iq" and s["classifier"] == "linear_svm" and not s.get("blocked")
    ]
    if main:
        cm = main[0]["scores"]["confusion"]
        labels = class_order + [REJECT]
        mat = np.array([[cm[t].get(p, 0) for p in labels] for t in class_order], dtype=float)
        fig, ax = plt.subplots(figsize=(10.8, 8.6))
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(class_order)))
        ax.set_xticklabels([x.replace("｜", "\n") for x in labels], rotation=75, ha="right")
        ax.set_yticklabels([x.replace("｜", "\n") for x in class_order])
        ax.set_xlabel("预测")
        ax.set_ylabel("真值")
        ax.set_title("主划分：20 格进度 I/Q → 线性 SVM")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mat[i, j]:
                    ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = fig_dir / f"{PREFIX}_main_confusion.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(str(p))

    # Main-split leaderboard for required single-input rows.
    wanted = [
        ("C_iq", "linear_svm", "进度I/Q 线性SVM"),
        ("C_iq", "rbf_svm", "进度I/Q RBF"),
        ("C_iq", "rf", "进度I/Q 森林"),
        ("C_iq", "dtw", "进度I/Q DTW"),
        ("C_iq", "cnn1d", "进度I/Q 1D CNN"),
        ("C_amp", "linear_svm", "进度幅值 线性SVM"),
        ("C_amp", "cnn1d", "进度幅值 1D CNN"),
        ("doppler", "linear_svm", "双边谱 线性SVM"),
        ("doppler", "cnn2d", "双边谱 2D CNN"),
        ("A", "linear_svm", "四段统计 线性SVM"),
        ("A", "rf", "四段统计 森林"),
        ("real_iq", "linear_svm", "真实秒轴I/Q"),
        ("C_iq80", "linear_svm", "80格进度I/Q"),
        ("T", "linear_svm", "仅时长"),
        ("date", "linear_svm", "仅日期"),
        ("majority", "majority", "多数类"),
    ]
    labels = []
    vals = []
    for inp, clf, lab in wanted:
        hits = [
            s["scores"]["macro_f1"]
            for s in summaries
            if s.get("is_main") and s["input"] == inp and s["classifier"] == clf and not s.get("blocked")
        ]
        labels.append(lab)
        vals.append(float(np.mean(hits)) if hits else np.nan)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.barh(labels[::-1], vals[::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("主划分 macro-F1")
    ax.set_title("十五类主划分：单输入对照")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_main_leaderboard.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = np.arange(len(features))
    ax.scatter(xs, [f["coverage"]["n_progress_empty_bins"] for f in features], label="进度空格", s=18)
    ax.scatter(
        xs,
        [0 if f["coverage"]["n_real_empty_bins"] is None else f["coverage"]["n_real_empty_bins"] for f in features],
        label="秒轴空格",
        s=18,
    )
    ax.set_xlabel("建模试次")
    ax.set_ylabel("空格数")
    ax.set_title("进度格与真实秒轴空格")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_empty_bins.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    n_valid = [f.get("n_valid_windows", 0) for f in features]
    ax.hist(n_valid, bins=range(0, max(n_valid + [1]) + 2))
    ax.set_xlabel("有效谱窗数")
    ax.set_ylabel("试次数")
    ax.set_title("双边谱有效窗覆盖")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_doppler_support.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    reject_counts = {}
    for s in summaries:
        if s.get("blocked"):
            continue
        key = f"{s['input']}|{s['classifier']}"
        reject_counts[key] = reject_counts.get(key, 0) + int(s["scores"]["n_reject"])
    items = sorted(reject_counts.items(), key=lambda kv: kv[1], reverse=True)[:16]
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1])
    ax.set_xlabel("十划分累计拒判次数")
    ax.set_title("拒判计数（含种子）")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_reject_counts.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p))
    return paths


def run_previous_correction(report_dir: Path) -> dict:
    rec = correct_previous_round(ROOT)
    pred_path = report_dir / "ipt_trajectory_plane_reject_correction_predictions.csv"
    sum_path = report_dir / "ipt_trajectory_plane_reject_correction_summaries.csv"
    json_path = report_dir / "ipt_trajectory_plane_reject_correction.json"
    write_csv(pred_path, rec["corrected_predictions"])
    write_csv(sum_path, rec["corrected_summaries"])
    slim = {k: v for k, v in rec.items() if k not in {"corrected_predictions", "corrected_summaries"}}
    slim["outputs"] = {"predictions": str(pred_path), "summaries": str(sum_path)}
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(slim), handle, ensure_ascii=False, indent=2)
    print("wrote", json_path)
    print(
        "previous correction",
        "affected",
        rec["n_affected_split_trials"],
        "changed_rows",
        rec["n_prediction_rows_changed"],
        "score_groups",
        rec["n_score_groups_changed"],
        "overfit",
        rec["overfit_old"],
        "->",
        rec["overfit_final"],
    )
    return slim


def main() -> None:
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    report_dir = Path(dirs["reports_dir"])
    fig_dir = Path(dirs["figures_dir"])
    if args.correct_previous:
        run_previous_correction(report_dir)
        return

    cfg = load_pilot_config(Path(args.config))
    frozen = freeze_trials(cfg, ROOT)
    checks = run_self_checks(cfg, frozen)
    print("self_check", checks.get("pass"), "events", frozen["n_event_pairs"], "model", frozen["n_model_trials"], "static", frozen["n_static"])
    if args.self_check_only:
        print(json.dumps(json_ready(checks), ensure_ascii=False, indent=2))
        return

    features = [extract_trial_features(t, cfg) for t in frozen["trials"]]
    extra_feats = [extract_trial_features(t, cfg) for t in frozen["extra_trials"]]
    window_rows = []
    doppler_rows = []
    for trial, feat in zip(frozen["trials"], features):
        d = trial_doppler_windows(trial, feat)
        feat["doppler"] = d["doppler"]
        feat["doppler_ok"] = bool(d["signal_ok"])
        feat["n_valid_windows"] = d["n_valid_windows"]
        feat["n_candidate_windows"] = d["n_candidate_windows"]
        window_rows.extend(d["window_rows"])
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
        print("doppler", feat["trial_id"], d["n_valid_windows"], "/", d["n_candidate_windows"], flush=True)

    npz_cmp = compare_old_npz(features, ROOT / cfg.get("old_feature_npz", "outputs/reports/ipt_trajectory_plane_features.npz"))
    print("old npz compare", npz_cmp, flush=True)

    print("precompute DTW caches", flush=True)
    dtw_caches = {
        "progress_iq": precompute_dtw_cache(features, "progress_iq"),
        "progress_amp": precompute_dtw_cache(features, "progress_amp"),
        "variable_iq": precompute_dtw_cache(features, "variable_iq"),
    }
    print("DTW caches ready", flush=True)

    feat_map = {f["trial_id"]: f for f in features}
    tasks = build_tasks(features, list(cfg["class_order"]))
    methods = methods_for_pilot()
    if args.skip_cnn:
        methods = [m for m in methods if m["classifier"] not in {"cnn1d", "cnn2d"}]

    pred_rows = []
    summaries = []
    # Main split first, then the remaining nine.
    tasks_ordered = [t for t in tasks if t["is_main"]] + [t for t in tasks if not t["is_main"]]
    for task in tasks_ordered:
        for spec in methods:
            for seed in spec["seeds"]:
                rows, summary = evaluate_one(task, feat_map, spec, seed, dtw_caches)
                pred_rows.extend(rows)
                summaries.append(summary)
                f1 = summary.get("scores", {}).get("macro_f1")
                print(
                    f"{task['task_id']} {spec['input']} {spec['classifier']} seed={seed} F1={f1} blocked={summary.get('blocked')}",
                    flush=True,
                )

    events_path = report_dir / f"{PREFIX}_events.csv"
    coverage_path = report_dir / f"{PREFIX}_coverage.csv"
    splits_path = report_dir / f"{PREFIX}_splits.csv"
    pred_path = report_dir / f"{PREFIX}_predictions.csv"
    paired_path = report_dir / f"{PREFIX}_paired.csv"
    npz_path = report_dir / f"{PREFIX}_features.npz"
    json_path = report_dir / f"{PREFIX}_results.json"
    window_path = report_dir / f"{PREFIX}_doppler_windows.csv"

    event_out = [{k: v for k, v in r.items() if k != "raw"} for r in frozen["event_rows"]]
    event_out.extend(frozen["static_rows"])
    write_csv(events_path, event_out)
    coverage_rows = []
    doppler_map = {r["trial_id"]: r for r in doppler_rows}
    for f in features + extra_feats:
        row = dict(f["coverage"])
        extra = doppler_map.get(f["trial_id"], {})
        row.update({k: extra.get(k) for k in ("n_candidate_windows", "n_valid_windows", "n_valid_tone_windows", "doppler_ok")})
        coverage_rows.append(row)
    write_csv(coverage_path, coverage_rows)
    write_csv(window_path, window_rows)
    split_rows = []
    for task in tasks:
        for tid in task["train_ids"]:
            split_rows.append({**{k: task[k] for k in ("task_id", "task_family", "scope", "split_id", "is_main")}, "trial_id": tid, "role": "train"})
        for tid in task["val_ids"]:
            split_rows.append({**{k: task[k] for k in ("task_id", "task_family", "scope", "split_id", "is_main")}, "trial_id": tid, "role": "val"})
    write_csv(splits_path, split_rows)
    write_csv(pred_path, pred_rows)
    paired, diagnostics = paired_and_diagnostics(summaries, pred_rows, features, cfg)
    write_csv(paired_path, paired)
    retrain_rows = common_support_retrain(features, tasks, list(cfg["class_order"]))
    retrain_path = report_dir / f"{PREFIX}_common_retrain.json"
    with retrain_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready({"rows": retrain_rows}), handle, ensure_ascii=False, indent=2)
    save_features_npz(npz_path, features, extra_feats, window_rows)

    reload_pred = read_csv(pred_path)
    recomputed = recompute_from_predictions(reload_pred, tasks)
    reload_ok = True
    rec_index = {(r["task_id"], r["input"], r["classifier"], r["seed"]): r for r in recomputed}
    key_mismatch = []
    for s in summaries:
        key = (s["task_id"], s["input"], s["classifier"], "" if s["seed"] is None else str(s["seed"]))
        got = rec_index.get(key)
        if got is None or abs(float(got["macro_f1"]) - float(s["scores"]["macro_f1"])) > 1e-12:
            reload_ok = False
            key_mismatch.append(key)
            break
        if int(got["n_reject"]) != int(s["scores"]["n_reject"]) or int(got["n"]) != int(s["scores"]["n"]):
            reload_ok = False
            key_mismatch.append(key)
            break

    fig_paths = plot_all(features, summaries, cfg, fig_dir)
    results = {
        "config": str(Path(args.config).as_posix()),
        "command": " ".join(sys.argv),
        "env": env_report(),
        "n_classes": 15,
        "class_order": cfg["class_order"],
        "user_override": {
            "unconfirmed_attributes": "not filled; reverse Z is not original-path retrace",
            "class_definition": "7 + 8 = 15; horizontal and vertical trajectory recordings are distinct classes",
        },
        "self_checks": checks,
        "files": frozen["files"],
        "anomalies": frozen["anomalies"],
        "event_compare": frozen["event_compare"],
        "n_model_trials": frozen["n_model_trials"],
        "n_event_pairs": frozen["n_event_pairs"],
        "n_static": frozen["n_static"],
        "old_npz_compare": npz_cmp,
        "doppler_coverage": doppler_rows,
        "n_tasks": len(tasks),
        "n_summaries": len(summaries),
        "reload_ok": reload_ok,
        "reload_mismatch": key_mismatch,
        "summaries": summaries,
        "paired": paired,
        "diagnostics": diagnostics,
        "common_retrain": {"rows": retrain_rows},
        "figures": fig_paths,
        "outputs": {
            "events": str(events_path),
            "coverage": str(coverage_path),
            "splits": str(splits_path),
            "predictions": str(pred_path),
            "paired": str(paired_path),
            "features": str(npz_path),
            "doppler_windows": str(window_path),
            "common_retrain": str(retrain_path),
        },
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("wrote", json_path)
    print("reload_ok", reload_ok, "self_check", checks.get("pass"), "npz_compare", npz_cmp.get("pass"))


if __name__ == "__main__":
    main()
