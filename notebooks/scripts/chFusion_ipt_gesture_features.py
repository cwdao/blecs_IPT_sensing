"""IPT eleven-class gesture feature audit and classification entry.

New mixed-session logs are not in yet. This entry runs self-checks, cue-table
status, old-batch coverage, and writes a partial report index. It does not
train classifiers without legal leave-day folds.

Usage
-----
    python notebooks/scripts/chFusion_ipt_gesture_features.py --stage audit
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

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
from ble_analysis.ipt_gesture_features import (  # noqa: E402
    audit_old_batch_coverage,
    cues_are_unconfirmed,
    load_cues,
    run_self_checks,
    summarize_coverage,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

PREFIX = "ipt_gesture_features"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="audit", choices=["audit", "features", "evaluate", "report"])
    p.add_argument("--cues", default=str(ROOT / "docs" / "plans" / "ipt_gesture_features_cues.csv"))
    p.add_argument("--old-config", default=str(ROOT / "config" / "scenarios" / "ipt_amp_phase_20261223.json"))
    p.add_argument("--new-config", default="")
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


def plot_coverage(rows: list[dict], fig_dir: Path) -> list[str]:
    paths = []
    gestures = []
    for row in rows:
        if row["gesture_file_level"] not in gestures:
            gestures.append(row["gesture_file_level"])

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    data = [[r["stft_tone_ok"] for r in rows if r["gesture_file_level"] == g] for g in gestures]
    ax.boxplot(data, tick_labels=gestures, showfliers=True)
    ax.set_ylabel("完整 0.5 s 谱窗的 tone 数 / 72")
    ax.set_title("旧批次核心段完整谱窗覆盖（诊断，非十一类训练集）")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    p1 = fig_dir / f"{PREFIX}_old_stft_coverage.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    paths.append(str(p1))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for g in gestures:
        xs = [r["duration_s"] for r in rows if r["gesture_file_level"] == g]
        ys = [r["stft_tone_ok"] for r in rows if r["gesture_file_level"] == g]
        ax.scatter(xs, ys, label=g, s=36)
    ax.set_xlabel("实测时长 / s")
    ax.set_ylabel("完整谱窗 tone 数")
    ax.set_title("旧批次时长与完整谱窗覆盖")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p2 = fig_dir / f"{PREFIX}_old_duration_vs_coverage.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    paths.append(str(p2))
    return paths


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0], "executable": sys.executable}
    for name in ("numpy", "scipy", "matplotlib", "sklearn", "torch"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "present")
        except Exception:
            versions[name] = None
    return versions


def main() -> None:
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    report_dir = Path(dirs["reports_dir"])
    fig_dir = Path(dirs["figures_dir"])
    checks = run_self_checks()
    print("self_checks", checks["pass"], checks["failed"])
    if not checks["pass"]:
        raise RuntimeError(checks["failed"])

    cues = load_cues(Path(args.cues))
    new_config = Path(args.new_config) if args.new_config else None
    new_ready = bool(new_config and new_config.is_file())
    old = audit_old_batch_coverage(Path(args.old_config))
    summary = summarize_coverage(old["rows"])
    write_csv(report_dir / f"{PREFIX}_coverage.csv", old["rows"])
    write_csv(report_dir / f"{PREFIX}_events.csv", old["events"])
    write_csv(
        report_dir / f"{PREFIX}_splits.csv",
        [
            {
                "status": "blocked",
                "reason": "新十一类两天四会话尚未交接，不能建立留日或留会话折",
                "n_legal_folds": 0,
            }
        ],
    )
    write_csv(
        report_dir / f"{PREFIX}_predictions.csv",
        [],
        fieldnames=["method", "input", "seed", "trial_id", "y_true", "y_pred", "reject", "reason"],
    )
    write_csv(
        report_dir / f"{PREFIX}_paired.csv",
        [{"status": "blocked", "reason": "无合法分类折，不做方法配对差"}],
    )
    np.savez_compressed(
        report_dir / f"{PREFIX}_features.npz",
        source=np.array(["old_batch_20261223"] * old["n_trials"]),
        trial_id=np.array([r["trial_id"] for r in old["rows"]]),
        duration_s=np.array([r["duration_s"] for r in old["rows"]], dtype=float),
        stft_tone_ok=np.array([r["stft_tone_ok"] for r in old["rows"]], dtype=int),
        n_time_pairs=np.array([r["n_time_pairs"] for r in old["rows"]], dtype=int),
        usable_for_11class_train=np.zeros(old["n_trials"], dtype=bool),
    )
    figures = plot_coverage(old["rows"], fig_dir)

    blocked = {
        "new_data": "新十一类混合采集尚未交接，实际路径 [待确认]",
        "cues_unconfirmed": cues_are_unconfirmed(cues),
        "n_cues": len(cues),
        "classification": "无两天四会话合法折，不训练、不写假预测",
        "cnn": "当前解释器无 torch 时，C/D/F 网络分支阻塞",
        "ranging": "主线 B 挂起，本轮不执行",
        "p0": "docs/reports/ipt_diagnostic_correction_report.md",
    }
    results = {
        "plan": "docs/plans/ipt_gesture_features_plan.md",
        "stage": args.stage,
        "command": "python notebooks/scripts/chFusion_ipt_gesture_features.py --stage audit",
        "dependencies": dependency_versions(),
        "self_checks": checks,
        "old_batch_coverage": summary,
        "old_batch_note": old["note"],
        "new_config_ready": new_ready,
        "blocked": blocked,
        "figures": figures,
        "sklearn_note": "分类前需固定解释器。默认 WindowsApps Python 可能无 sklearn；Anaconda 有 sklearn。",
    }
    out = report_dir / f"{PREFIX}_results.json"
    with out.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("wrote", out)
    print("old trials", old["n_trials"], "cues", len(cues), "unconfirmed", blocked["cues_unconfirmed"])
    print("stft_tone_ok_median", summary.get("stft_tone_ok_median"))
    if args.stage != "audit":
        print("stage", args.stage, "blocked until new confirmed sessions exist")


if __name__ == "__main__":
    main()
