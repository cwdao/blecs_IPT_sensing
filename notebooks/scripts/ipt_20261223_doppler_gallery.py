"""December 23 IPT batch: range-Doppler and slow-time Doppler galleries.

Reuses the December 1 gesture QC chain: load_ipt, 30 ms slow-time fill,
IFFT, mean-subtraction MTI, whole-window range-Doppler, and signed STFT
on the static main-lobe complex series. Does not overwrite old gallery PNGs.

Usage
-----
    python notebooks/scripts/ipt_20261223_doppler_gallery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
SRC = ROOT / "src"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import ipt_gesture_visualization as viz  # noqa: E402
import ipt_range_time_movement as ipt  # noqa: E402
from ble_analysis.ipt_batch import build_batch_index, json_ready  # noqa: E402
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

CONFIG_PATH = ROOT / "config" / "scenarios" / "ipt_amp_phase_20261223.json"
PAD_S = 0.5
REP_RULE = "time-order median repetition, index n//2"


def process_file(audited: dict) -> dict:
    spec = audited["file_spec"]
    path = Path(audited["path"])
    t_s, h, _events = ipt.load_ipt(path)
    t_u, h_u = ipt.interpolate_slow_time(t_s, h)
    fs = 1.0 / ipt.DT_S
    t0 = float(audited["raw"]["t0_dev_ms"])
    processed = []
    failures = []
    for trial in audited["trials"]:
        start_s = (trial["start_ms"] - t0) / 1000.0
        end_s = (trial["end_ms"] - t0) / 1000.0
        try:
            result, metrics = viz.process_repetition(t_u, h_u, start_s, end_s, PAD_S, fs)
        except Exception as exc:
            failures.append({"trial_id": trial["trial_id"], "error": str(exc)})
            continue
        processed.append(
            {
                "trial_id": trial["trial_id"],
                "repeat_index": trial["repeat_index"],
                "result": result,
                "metrics": metrics,
            }
        )
    if not processed:
        raise RuntimeError(f"{spec['file']}: no successful repetitions")
    rep_index = len(processed) // 2
    return {
        "file": spec["file"],
        "gesture": spec["gesture"],
        "task": spec.get("task"),
        "n_reps": len(processed),
        "representative_rep_index": rep_index,
        "processed": processed,
        "failures": failures,
        "fs": fs,
    }


def _rep(row: dict) -> dict:
    return row["processed"][int(row["representative_rep_index"])]


def gallery_range_window(rows: list[dict]) -> tuple[float, float]:
    centers = [_rep(row)["result"]["range_static_m"] for row in rows]
    center = float(np.median(centers))
    return center - viz.RANGE_HALF_M, center + viz.RANGE_HALF_M


def save_gallery(rows: list[dict], kind: str, fig_dir: Path) -> Path:
    n = len(rows)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.6, 3.5 * nrows), sharex=False, sharey=True)
    axes = np.atleast_2d(axes)
    rmin, rmax = gallery_range_window(rows)
    last_im = None
    for ax, row in zip(axes.ravel(), rows):
        result = _rep(row)["result"]
        rep_i = int(row["representative_rep_index"])
        n_reps = int(row["n_reps"])
        if kind == "spectrogram":
            freq, time_s, zxx = viz.signed_spectrogram(viz.static_bin_mti(result), row["fs"])
            keep = (freq >= -viz.SPECTROGRAM_LIM_HZ) & (freq <= viz.SPECTROGRAM_LIM_HZ)
            freq, zxx = freq[keep], zxx[keep]
            db = ipt.db20(np.abs(zxx), floor_db=-28)
            extent = [float(time_s[0]), float(time_s[-1]), float(freq[0]), float(freq[-1])]
            last_im = ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="magma",
                vmin=-28,
                vmax=0,
                interpolation="nearest",
            )
            ax.axhline(0.0, color="w", lw=0.4, alpha=0.7)
            ax.set_ylim(-viz.SPECTROGRAM_LIM_HZ, viz.SPECTROGRAM_LIM_HZ)
        elif kind == "range_doppler":
            rr, rd = ipt.crop_range(result["rng"], np.abs(result["rd"]), rmin, rmax)
            keep = (result["fd"] >= -viz.DOPPLER_LIM_HZ) & (result["fd"] <= viz.DOPPLER_LIM_HZ)
            fd = result["fd"][keep]
            db = ipt.db20(rd[:, keep], floor_db=-28)
            extent = [float(fd[0]), float(fd[-1]), float(rr[0]), float(rr[-1])]
            last_im = ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="magma",
                vmin=-28,
                vmax=0,
                interpolation="nearest",
            )
            ax.axhline(result["range_static_m"], color="cyan", lw=0.6, ls="--", alpha=0.85)
            ax.axvline(0.0, color="w", lw=0.4, alpha=0.55)
            ax.set_xlim(-viz.DOPPLER_LIM_HZ, viz.DOPPLER_LIM_HZ)
        else:
            raise RuntimeError(kind)
        ax.set_title(f"{row['gesture']}  ·  重复 {rep_i + 1}/{n_reps}", fontsize=10)
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    xlabel = "慢时间 (s)" if kind == "spectrogram" else "多普勒 (Hz)"
    ylabel = "多普勒 (Hz)" if kind == "spectrogram" else "双程距离 (m)"
    for ax in axes[-1]:
        if ax.axison:
            ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    title = {
        "spectrogram": (
            f"2026-12-23 慢时间–有符号多普勒（主瓣 MTI 复数，Hann {viz.STFT_NPERSEG} 点 / "
            f"{viz.STFT_NPERSEG * ipt.DT_S:.2f} s，分辨率约 {1.0 / (viz.STFT_NPERSEG * ipt.DT_S):.2f} Hz；"
            "正负号尚未标定靠近/远离；各格按自身时长展开）"
        ),
        "range_doppler": (
            f"2026-12-23 距离–多普勒（整段一次 FFT，±{viz.DOPPLER_LIM_HZ:.1f} Hz；青线为静态主瓣）"
        ),
    }[kind]
    fig.suptitle(title, fontsize=11, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.95))
    cax = fig.add_axes([0.93, 0.12, 0.015, 0.72])
    fig.colorbar(last_im, cax=cax, label="相对该格峰值 (dB)")
    name = {
        "spectrogram": "ipt_20261223_gallery_spectrogram.png",
        "range_doppler": "ipt_20261223_gallery_range_doppler.png",
    }[kind]
    out = fig_dir / name
    fig.savefig(out)
    plt.close(fig)
    return out


def save_per_gesture(row: dict, fig_dir: Path) -> Path:
    result = _rep(row)["result"]
    processed = row["processed"]
    centers = [p["metrics"]["range_static_m"] for p in processed if np.isfinite(p["metrics"]["range_static_m"])]
    center = float(np.median(centers)) if centers else float(result["range_static_m"])
    rmin, rmax = center - viz.RANGE_HALF_M, center + viz.RANGE_HALF_M
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

    freq, time_s, zxx = viz.signed_spectrogram(viz.static_bin_mti(result), row["fs"])
    keep = (freq >= -viz.SPECTROGRAM_LIM_HZ) & (freq <= viz.SPECTROGRAM_LIM_HZ)
    freq, zxx = freq[keep], zxx[keep]
    db = ipt.db20(np.abs(zxx), floor_db=-28)
    extent = [float(time_s[0]), float(time_s[-1]), float(freq[0]), float(freq[-1])]
    im0 = axes[0].imshow(
        db, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=-28, vmax=0, interpolation="nearest"
    )
    axes[0].axhline(0.0, color="w", lw=0.4, alpha=0.7)
    axes[0].set_xlabel("慢时间 (s)")
    axes[0].set_ylabel("多普勒 (Hz)")
    axes[0].set_title("慢时间–有符号多普勒")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="dB")

    rr, rd = ipt.crop_range(result["rng"], np.abs(result["rd"]), rmin, rmax)
    keep_f = (result["fd"] >= -viz.DOPPLER_LIM_HZ) & (result["fd"] <= viz.DOPPLER_LIM_HZ)
    fd = result["fd"][keep_f]
    db_rd = ipt.db20(rd[:, keep_f], floor_db=-28)
    extent_rd = [float(fd[0]), float(fd[-1]), float(rr[0]), float(rr[-1])]
    im1 = axes[1].imshow(
        db_rd, origin="lower", aspect="auto", extent=extent_rd, cmap="magma", vmin=-28, vmax=0, interpolation="nearest"
    )
    axes[1].axhline(result["range_static_m"], color="cyan", lw=0.7, ls="--", alpha=0.85)
    axes[1].axvline(0.0, color="w", lw=0.4, alpha=0.6)
    axes[1].set_xlim(-viz.DOPPLER_LIM_HZ, viz.DOPPLER_LIM_HZ)
    axes[1].set_xlabel("多普勒 (Hz)")
    axes[1].set_ylabel("双程距离 (m)")
    axes[1].set_title(f"距离–多普勒 ±{viz.DOPPLER_LIM_HZ:.1f} Hz")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="dB")

    fig.suptitle(
        f"{row['gesture']} · 重复 {row['representative_rep_index'] + 1}/{row['n_reps']} · {row['file']}",
        y=1.02,
    )
    fig.tight_layout()
    safe = row["gesture"].replace("/", "_")
    out = fig_dir / f"ipt_20261223_{safe}_doppler.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ipt.setup_style()
    ipt.self_check_range_axis()
    dirs = ensure_output_dirs(ROOT)
    fig_dir = Path(dirs["figures_dir"])
    report_dir = Path(dirs["reports_dir"])
    index = build_batch_index(CONFIG_PATH, ROOT)
    rows = [process_file(audited) for audited in index["files"]]
    figures = [
        save_gallery(rows, "range_doppler", fig_dir),
        save_gallery(rows, "spectrogram", fig_dir),
    ]
    figures.extend(save_per_gesture(row, fig_dir) for row in rows)
    summary = {
        "batch": index["summary"],
        "config": str(CONFIG_PATH),
        "pad_s": PAD_S,
        "representative_rule": REP_RULE,
        "interpolation_dt_s": ipt.DT_S,
        "doppler_lim_hz": viz.DOPPLER_LIM_HZ,
        "spectrogram_lim_hz": viz.SPECTROGRAM_LIM_HZ,
        "stft_nperseg": viz.STFT_NPERSEG,
        "note": "正负多普勒尚未标定靠近/远离。旧九手势 gallery 未覆盖。",
        "gestures": [
            {
                "file": row["file"],
                "gesture": row["gesture"],
                "n_reps": row["n_reps"],
                "representative_rep_index": row["representative_rep_index"],
                "failures": row["failures"],
                "range_static_m": _rep(row)["result"]["range_static_m"],
                "duration_s": _rep(row)["metrics"]["duration_s"],
                "n_samples": _rep(row)["metrics"]["n_samples"],
            }
            for row in rows
        ],
        "figures": [str(p) for p in figures],
    }
    out_json = report_dir / "ipt_20261223_doppler_gallery_summary.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(summary), handle, ensure_ascii=False, indent=2)
    print("wrote", out_json)
    for path in figures:
        print(path)


if __name__ == "__main__":
    main()
