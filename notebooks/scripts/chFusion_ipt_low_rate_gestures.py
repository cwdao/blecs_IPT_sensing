"""Low-rate IPT gesture feature validation for batch ipt_20261223.

Usage
-----
    python notebooks/scripts/chFusion_ipt_low_rate_gestures.py
    python notebooks/scripts/chFusion_ipt_low_rate_gestures.py --config config/scenarios/ipt_amp_phase_20261223.json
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

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ipt_range_time_movement as ipt  # noqa: E402
from ble_analysis.ipt_amp_phase import file_reference, nanmedian, trial_mean_reference, valid_tones  # noqa: E402
from ble_analysis.ipt_batch import (  # noqa: E402
    EVENTS_CSV_NAME,
    N_GRID,
    build_batch_index,
    json_ready,
    slice_mask,
    write_events_csv,
)
from ble_analysis.ipt_low_rate_gestures import (  # noqa: E402
    TONES,
    choose_main_lobe,
    first_difference,
    four_seg_from_time,
    local_and_cumulative_phase,
    progress_grid,
    representation_series,
    resample_complex,
    rotation_over_pairs,
    self_checks,
    stft_band_features,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

REPS = ("H", "M", "Z_file", "D")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.grid": False,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "font.size": 9,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
        }
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config" / "scenarios" / "ipt_amp_phase_20261223.json"))
    return p.parse_args()


def window_indices(t_dev_ms, start_ms, end_ms):
    return np.flatnonzero(slice_mask(t_dev_ms, start_ms, end_ms))


def tone_uniform_median(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def process_trial(audited, trial, z_center, z_ok) -> dict:
    raw = audited["raw"]
    h, valid, t = raw["h"], raw["valid"], raw["t_dev_ms"]
    reset = audited["reset_flags"]
    med_dt = audited["interval"]["dt_median_ms"]
    start_ms, end_ms = trial["start_ms"], trial["end_ms"]
    idx = window_indices(t, start_ms, end_ms)
    t_win = t[idx]
    t_rel = (t_win - start_ms) / 1000.0
    m_center, m_ok = trial_mean_reference(h, valid, t, start_ms, end_ms)

    reps = {}
    xH, vH = representation_series(h, valid, "H")
    reps["H"] = (xH, vH)
    xM, vM = representation_series(h, valid, "M", m_center)
    vM = vM & m_ok[:, None]
    reps["M"] = (xM, vM)
    if z_center is not None:
        xZ, vZ = representation_series(h, valid, "Z_file", z_center)
        vZ = vZ & z_ok[:, None]
        reps["Z_file"] = (xZ, vZ)
    else:
        reps["Z_file"] = (None, None)
    d, vd, t_mid = first_difference(h, valid, t, med_dt, reset)
    reps["D"] = (d, vd)

    # main lobe from original H in the core window
    lobe = choose_main_lobe(h[:, idx], valid[:, idx]) if idx.size else None

    feat = {
        "trial_id": trial["trial_id"],
        "file": trial["file"],
        "gesture": trial["gesture"],
        "task": trial["task"],
        "stage": trial["stage"],
        "repeat_index": trial["repeat_index"],
        "duration_s": trial["duration_s"],
        "n_frames": int(idx.size),
        "gap_before_s": trial["gap_before_s"],
        "n_frames_pre_0p5s": trial["n_frames_pre_0p5s"],
        "main_lobe_bin": lobe,
        "reps": {},
        "shortcut": {
            "duration_s": trial["duration_s"],
            "gap_before_s": trial["gap_before_s"],
            "n_frames": int(idx.size),
            "missing_rate": float(1.0 - np.mean(valid[TONES][:, idx])) if idx.size else None,
            "pre_0p5s_note": "动作前 0.5 s 未确认为静止，不能当作起姿捷径真值窗",
        },
    }

    series_keep = {}
    for name in REPS:
        x, v = reps[name]
        if x is None:
            feat["reps"][name] = {"available": False, "reason": "missing_reference"}
            continue
        amp_tone = []
        energy_tone = []
        signed_tone = []
        unsigned_tone = []
        iq_prog = []
        cover_tone = []
        phase_local = []
        phase_cum = []
        phase_ok = 0
        near_half = []
        for k in TONES:
            if name == "D":
                tw = t_mid[idx]
                xx = x[k, idx]
                vv = v[k, idx]
            else:
                tw = t[idx]
                xx = x[k, idx]
                vv = v[k, idx]
            amp = np.abs(xx)
            energy = amp ** 2
            amp_seg = four_seg_from_time(tw, np.where(vv, amp, np.nan), start_ms, end_ms)
            en_seg = four_seg_from_time(tw, np.where(vv, energy, np.nan), start_ms, end_ms)
            amp_tone.append(amp_seg["mean"])
            energy_tone.append(en_seg["mean"])
            t_rot = t if name != "D" else np.where(np.isfinite(t_mid), t_mid, t)
            rot = rotation_over_pairs(x[k], v[k], t_rot, idx, med_dt, reset)
            signed_tone.append(rot["signed"])
            unsigned_tone.append(rot["unsigned"])
            cover_tone.append(float(np.mean(vv)) if vv.size else 0.0)
            iq_prog.append(
                {
                    "I": progress_grid(tw, np.where(vv, xx.real, np.nan), start_ms, end_ms).tolist(),
                    "Q": progress_grid(tw, np.where(vv, xx.imag, np.nan), start_ms, end_ms).tolist(),
                }
            )
            ph = local_and_cumulative_phase(np.where(vv, xx, np.nan + 1j * np.nan), vv)
            if ph.get("valid"):
                phase_ok += 1
                phase_local.append(ph["local_seg_mean"])
                phase_cum.append(ph["cum_seg_mean"])
            # near half-turn fraction on valid pairs
            if idx.size >= 2:
                both = vv[:-1] & vv[1:]
                if np.any(both):
                    qq = xx[1:] * np.conjugate(xx[:-1])
                    dd = np.angle(qq)
                    near_half.append(float(np.mean(np.abs(dd[both]) >= 0.9 * np.pi)))

        # Uniform amplitude change: per-tone temporal std, then equal-weight mean
        amp_std = []
        for k in TONES:
            xx = x[k, idx]
            vv = v[k, idx]
            sl = np.abs(xx[vv])
            amp_std.append(float(np.std(sl)) if sl.size else np.nan)
        # main-lobe series for STFT: reconstruct CIR each frame from original H, pick fixed lobe
        lobe_series = np.full(idx.size, np.nan + 1j * np.nan)
        lobe_valid = np.zeros(idx.size, dtype=bool)
        if lobe is not None and idx.size:
            for j, fi in enumerate(idx):
                frame = h[:, fi].copy()
                miss = ~valid[:, fi]
                frame[miss] = 0.0
                frame[list(ipt.STRUCTURAL_GAP)] = 0.0
                cir, _ = ipt.range_profiles(frame[:, None])
                lobe_series[j] = cir[lobe, 0]
                lobe_valid[j] = True
            if name != "H":
                # apply same representation on the already selected lobe series
                if name == "M":
                    mu = np.mean(lobe_series[lobe_valid])
                    lobe_series = lobe_series - mu
                elif name == "Z_file":
                    zf = audited.get("z_file_static")
                    if zf is not None:
                        zidx = window_indices(t, zf["start_ms"], zf["end_ms"])
                        lobe_static = []
                        for fi in zidx:
                            frame = h[:, fi].copy()
                            miss = ~valid[:, fi]
                            frame[miss] = 0.0
                            frame[list(ipt.STRUCTURAL_GAP)] = 0.0
                            cir, _ = ipt.range_profiles(frame[:, None])
                            lobe_static.append(cir[lobe, 0])
                        if lobe_static:
                            lobe_series = lobe_series - np.mean(lobe_static)
                elif name == "D":
                    dser = np.full_like(lobe_series, np.nan + 1j * np.nan)
                    dser[1:] = lobe_series[1:] - lobe_series[:-1]
                    lobe_series = dser
                    lobe_valid[0] = False

        fs = 1000.0 / med_dt if med_dt else None
        stft_lobe = None
        stft_tones = None
        if fs and idx.size:
            t_s = (t[idx] - t[idx][0]) / 1000.0
            stft_lobe = stft_band_features(t_s, lobe_series, lobe_valid, fs, med_dt / 1000.0)
            # per-tone STFT then equal-weight mean of signed balance / band means
            balances = []
            fold_means = []
            n_ok_stft = 0
            for k in TONES:
                xx = x[k, idx] if name != "D" else x[k, idx]
                vv = v[k, idx]
                st = stft_band_features(t_s, xx, vv, fs, med_dt / 1000.0)
                w = (st.get("windows") or {}).get("w0p5") or {}
                if st.get("valid") and w.get("valid"):
                    n_ok_stft += 1
                    balances.append(w.get("signed_balance"))
                    fold_means.append(((w.get("fold_0_4") or {}).get("mean")))
            stft_tones = {
                "n_tone_ok": n_ok_stft,
                "signed_balance_uniform": float(np.mean([b for b in balances if b is not None])) if balances else None,
                "fold_0_4_uniform": float(np.nanmean(fold_means)) if fold_means else None,
            }

        # sampling sensitivity on Uniform mean amplitude of this representation
        samp = {"native_fs_hz": fs, "eligible": bool(fs and fs > 20.0)}
        if samp["eligible"] and idx.size:
            t_s = (t[idx] - t[idx][0]) / 1000.0
            # use a mid-coverage tone
            k0 = int(TONES[len(TONES) // 2])
            xx = x[k0, idx]
            vv = v[k0, idx]
            native_rot = rotation_over_pairs(x[k0], v[k0], t, idx, med_dt, reset)
            aa = resample_complex(t_s, xx, vv, 20.0, "antialias", med_dt / 1000.0)
            dd = resample_complex(t_s, xx, vv, 20.0, "direct", med_dt / 1000.0)
            def series_profile(pack):
                if pack is None:
                    return None
                tt, yy = pack
                amp = np.abs(yy)
                return {
                    "n": int(np.sum(np.isfinite(amp))),
                    "coverage": float(np.mean(np.isfinite(amp))),
                    "amp_mean": float(np.nanmean(amp)) if np.any(np.isfinite(amp)) else None,
                    "amp_std": float(np.nanstd(amp)) if np.any(np.isfinite(amp)) else None,
                }
            samp.update(
                {
                    "tone": k0,
                    "native_signed": native_rot["signed"],
                    "antialias_20hz": series_profile(aa),
                    "direct_20hz": series_profile(dd),
                }
            )

        feat["reps"][name] = {
            "available": True,
            "coverage_median": tone_uniform_median(cover_tone),
            "amp_seg_tone_median": [
                tone_uniform_median([row[i] for row in amp_tone]) for i in range(4)
            ],
            "energy_seg_tone_median": [
                tone_uniform_median([row[i] for row in energy_tone]) for i in range(4)
            ],
            "uniform_amp_std": float(np.nanmean(amp_std)) if np.any(np.isfinite(amp_std)) else None,
            "signed_uniform": float(np.mean([s for s in signed_tone if s is not None])) if any(s is not None for s in signed_tone) else None,
            "unsigned_uniform": float(np.mean([s for s in unsigned_tone if s is not None])) if any(s is not None for s in unsigned_tone) else None,
            "signed_median": tone_uniform_median(signed_tone),
            "n_tone_signed": int(sum(s is not None for s in signed_tone)),
            "phase_tone_ok": phase_ok,
            "phase_coverage": phase_ok / max(len(TONES), 1),
            "near_half_median": tone_uniform_median(near_half),
            "stft_main_lobe": stft_lobe,
            "stft_tones": stft_tones,
            "sampling": samp,
        }
        series_keep[name] = {
            "amp_uniform": np.nanmean(
                np.vstack([np.where(v[k, idx], np.abs(x[k, idx]), np.nan) for k in TONES]),
                axis=0,
            )
            if idx.size
            else np.array([]),
            "t_rel": t_rel if name != "D" else (t_mid[idx] - start_ms) / 1000.0,
        }
        # keep one representative complex trajectory for plotting: median-energy tone
        e_tone = []
        for k in TONES:
            sl = x[k, idx]
            vv = v[k, idx]
            e_tone.append(float(np.nanmean(np.abs(sl[vv]) ** 2)) if np.any(vv) else -1)
        k_rep = int(TONES[int(np.argmax(e_tone))]) if e_tone else int(TONES[0])
        series_keep[name]["rep_tone"] = k_rep
        series_keep[name]["rep_x"] = x[k_rep, idx]
        series_keep[name]["rep_valid"] = v[k_rep, idx]
        if name in {"Z_file", "M"}:
            ph = local_and_cumulative_phase(
                np.where(v[k_rep, idx], x[k_rep, idx], np.nan + 1j * np.nan),
                v[k_rep, idx],
            )
            series_keep[name]["phase"] = ph

    feat["_series"] = series_keep
    return feat


def flatten_features(feats: list[dict]) -> list[dict]:
    rows = []
    for f in feats:
        for name, rd in f["reps"].items():
            row = {
                "trial_id": f["trial_id"],
                "file": f["file"],
                "gesture": f["gesture"],
                "task": f["task"],
                "repeat_index": f["repeat_index"],
                "duration_s": f["duration_s"],
                "rep": name,
                "available": rd.get("available"),
                "coverage_median": rd.get("coverage_median"),
                "uniform_amp_std": rd.get("uniform_amp_std"),
                "signed_uniform": rd.get("signed_uniform"),
                "unsigned_uniform": rd.get("unsigned_uniform"),
                "signed_median": rd.get("signed_median"),
                "phase_coverage": rd.get("phase_coverage"),
                "near_half_median": rd.get("near_half_median"),
                "missing_rate": f["shortcut"]["missing_rate"],
                "gap_before_s": f["shortcut"]["gap_before_s"],
            }
            if rd.get("available"):
                for i, val in enumerate(rd.get("amp_seg_tone_median") or []):
                    row[f"amp_seg{i+1}"] = val
                for i, val in enumerate(rd.get("energy_seg_tone_median") or []):
                    row[f"energy_seg{i+1}"] = val
                st = ((rd.get("stft_main_lobe") or {}).get("windows") or {}).get("w0p5") or {}
                row["stft_lobe_signed_balance"] = st.get("signed_balance")
                row["stft_tone_signed_balance"] = (rd.get("stft_tones") or {}).get("signed_balance_uniform")
                samp = rd.get("sampling") or {}
                row["native_fs_hz"] = samp.get("native_fs_hz")
                aa = samp.get("antialias_20hz") or {}
                dd = samp.get("direct_20hz") or {}
                row["aa20_coverage"] = aa.get("coverage")
                row["dir20_coverage"] = dd.get("coverage")
                row["aa20_amp_std"] = aa.get("amp_std")
                row["dir20_amp_std"] = dd.get("amp_std")
            rows.append(row)
    return rows


def plot_revisit(index, fig_dir: Path) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.4), sharex=True)
    for audited in index["files"]:
        per = audited["revisit"]["per_tone"]
        tones = [p["tone"] for p in per if not p["structural_gap"]]
        cov = [p["coverage"] for p in per if not p["structural_gap"]]
        rev = [p["revisit_median_ms"] for p in per if not p["structural_gap"]]
        axes[0].plot(tones, cov, marker=".", lw=1, label=audited["file_spec"]["gesture"])
        axes[1].plot(tones, rev, marker=".", lw=1, label=audited["file_spec"]["gesture"])
    axes[0].set_ylabel("覆盖率")
    axes[0].set_title("逐 tone 有效覆盖率（设备帧时间近似）")
    axes[1].set_ylabel("重访间隔中位 / ms")
    axes[1].set_xlabel("物理频点")
    axes[1].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_revisit.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_complex_traj(feats, fig_dir: Path) -> str:
    gestures = []
    for f in feats:
        if f["gesture"] not in gestures:
            gestures.append(f["gesture"])
    fig, axes = plt.subplots(len(gestures), 4, figsize=(12.8, 2.1 * len(gestures)))
    reps = ["H", "M", "Z_file", "D"]
    for i, g in enumerate(gestures):
        item = next(f for f in feats if f["gesture"] == g and f["repeat_index"] == 3)
        for j, rep in enumerate(reps):
            ax = axes[i, j]
            ser = (item.get("_series") or {}).get(rep) or {}
            x = ser.get("rep_x")
            v = ser.get("rep_valid")
            if x is None:
                ax.set_axis_off()
                continue
            xx = x[v]
            ax.plot(xx.real, xx.imag, lw=0.9)
            ax.scatter(xx.real[:1], xx.imag[:1], c="C2", s=12)
            ax.set_aspect("equal", adjustable="datalim")
            if i == 0:
                ax.set_title(rep)
            if j == 0:
                ax.set_ylabel(g)
    fig.suptitle("代表重复（第 3 次）复平面轨迹：静态抑制前后")
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_complex_traj.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_phase_controls(feats, fig_dir: Path) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6))
    examples = [("推", "Z_file"), ("拉", "Z_file"), ("左到右", "Z_file"), ("右到左", "Z_file")]
    for ax, (g, rep) in zip(axes.ravel(), examples):
        item = next(f for f in feats if f["gesture"] == g and f["repeat_index"] == 3)
        ph = ((item.get("_series") or {}).get(rep) or {}).get("phase") or {}
        if not ph.get("valid"):
            ax.set_title(f"{g} · {rep} · 相位对照无效")
            continue
        loc = ph["local_delta"]
        cum = ph["cum"]
        ax.plot(np.arange(1, loc.size + 1), loc, label="局部主值增量")
        ax.plot(np.arange(cum.size), cum, label="累计相位")
        ax.set_title(f"{g} 第3次 · {rep} · tone {(item['_series'][rep]['rep_tone'])}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_phase_local_cum.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_signed_features(rows, fig_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    gestures = []
    for r in rows:
        if r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    for ax, rep in zip(axes, ["H", "Z_file"]):
        data_s, data_u, labels = [], [], []
        for g in gestures:
            signed = [r["signed_uniform"] for r in rows if r["gesture"] == g and r["rep"] == rep and r.get("signed_uniform") is not None]
            unsigned = [r["unsigned_uniform"] for r in rows if r["gesture"] == g and r["rep"] == rep and r.get("unsigned_uniform") is not None]
            data_s.append(signed)
            data_u.append(unsigned)
            labels.append(g)
        ax.boxplot(data_s, tick_labels=labels)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(f"有符号旋向 · {rep}")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_signed_rotation.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_static_suppression(rows, fig_dir: Path) -> str:
    gestures = []
    for r in rows:
        if r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    x = np.arange(len(gestures))
    width = 0.2
    for i, rep in enumerate(["H", "M", "Z_file", "D"]):
        vals = []
        for g in gestures:
            sub = [r["uniform_amp_std"] for r in rows if r["gesture"] == g and r["rep"] == rep and r.get("uniform_amp_std") is not None]
            vals.append(float(np.median(sub)) if sub else np.nan)
        ax.bar(x + (i - 1.5) * width, vals, width, label=rep)
    ax.set_xticks(x)
    ax.set_xticklabels(gestures, rotation=25, ha="right")
    ax.set_ylabel("Uniform 幅值时间标准差中位")
    ax.set_title("不同静态抑制路径下的动作内幅值变化")
    ax.legend()
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_static_suppression.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_sampling(rows, fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    gestures = []
    for r in rows:
        if r["rep"] == "H" and r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    x = np.arange(len(gestures))
    native, aa, dd = [], [], []
    for g in gestures:
        sub = [r for r in rows if r["gesture"] == g and r["rep"] == "H"]
        native.append(nanmedian([r.get("uniform_amp_std") for r in sub]))
        aa.append(nanmedian([r.get("aa20_amp_std") for r in sub]))
        dd.append(nanmedian([r.get("dir20_amp_std") for r in sub]))
    ax.plot(x, native, "o-", label="原生约 33 Hz Uniform 幅值标准差")
    ax.plot(x, aa, "s-", label="抗混叠后 20 Hz 代表 tone 幅值标准差")
    ax.plot(x, dd, "^-", label="直接抽取 20 Hz 代表 tone 幅值标准差")
    ax.set_xticks(x)
    ax.set_xticklabels(gestures, rotation=25, ha="right")
    ax.set_title("采样敏感性：原生与两种 20 Hz 模拟（非正式 20 Hz 实测）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_sampling_sensitivity.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_stage1_energy(rows, fig_dir: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True)
    for ax, g in zip(axes, ["单次伸出收回", "伸出停顿收回", "连续两次推拉"]):
        for r in rows:
            if r["gesture"] != g or r["rep"] != "Z_file":
                continue
            ys = [r.get(f"energy_seg{i}") for i in range(1, 5)]
            ax.plot([1, 2, 3, 4], ys, marker="o", alpha=0.7, label=f"r{r['repeat_index']}")
        ax.set_title(g)
        ax.set_xlabel("核心段四等分")
    axes[0].set_ylabel("Z_file 能量四段中位")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    path = fig_dir / "ipt_low_rate_gestures_stage1_fourseg_energy.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def main() -> None:
    setup_style()
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    fig_dir = Path(dirs["figures_dir"])
    report_dir = Path(dirs["reports_dir"])
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    events_csv = report_dir / EVENTS_CSV_NAME
    index = build_batch_index(config_path, ROOT)
    if not events_csv.is_file():
        write_events_csv(index, events_csv)
    else:
        # regenerate to keep a single shared index
        write_events_csv(index, events_csv)

    checks = self_checks()
    print("self_checks", checks["pass"], checks)

    feats = []
    file_audits = []
    for audited in index["files"]:
        raw = audited["raw"]
        zf = audited.get("z_file_static")
        if zf is not None:
            z_center, z_ok = file_reference(raw["h"], raw["valid"], raw["t_dev_ms"], zf["start_ms"], zf["end_ms"])
        else:
            z_center, z_ok = None, None
        file_audits.append(
            {
                "file": audited["file_spec"]["file"],
                "gesture": audited["file_spec"]["gesture"],
                "interval": audited["interval"],
                "revisit_median_ms": audited["revisit"]["revisit_median_ms"],
                "revisit_p95_ms": audited["revisit"]["revisit_p95_ms"],
                "coverage_median": audited["revisit"]["coverage_median"],
                "n_reset_frames": audited["n_reset_frames"],
                "n_valid_min": int(np.min(raw["n_valid"])),
            }
        )
        for trial in audited["trials"]:
            feat = process_trial(audited, trial, z_center, z_ok)
            feats.append(feat)
            print(trial["trial_id"], trial["gesture"], "frames", feat["n_frames"])

    rows = flatten_features(feats)
    feat_csv = report_dir / "ipt_low_rate_gestures_features.csv"
    fields = sorted({k for r in rows for k in r})
    lead = ["trial_id", "file", "gesture", "task", "repeat_index", "duration_s", "rep", "available"]
    fields = lead + [k for k in fields if k not in lead]
    with feat_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    figs = [
        plot_revisit(index, fig_dir),
        plot_complex_traj(feats, fig_dir),
        plot_phase_controls(feats, fig_dir),
        plot_signed_features(rows, fig_dir),
        plot_static_suppression(rows, fig_dir),
        plot_sampling(rows, fig_dir),
        plot_stage1_energy(rows, fig_dir),
    ]

    # gesture summary
    gestures = []
    for r in rows:
        if r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    table = []
    for g in gestures:
        for rep in REPS:
            sub = [r for r in rows if r["gesture"] == g and r["rep"] == rep and r.get("available")]
            table.append(
                {
                    "gesture": g,
                    "rep": rep,
                    "n": len(sub),
                    "duration_median_s": nanmedian([r["duration_s"] for r in sub]),
                    "uniform_amp_std_median": nanmedian([r.get("uniform_amp_std") for r in sub]),
                    "signed_median": nanmedian([r.get("signed_uniform") for r in sub]),
                    "unsigned_median": nanmedian([r.get("unsigned_uniform") for r in sub]),
                    "phase_coverage_median": nanmedian([r.get("phase_coverage") for r in sub]),
                    "near_half_median": nanmedian([r.get("near_half_median") for r in sub]),
                    "missing_rate_median": nanmedian([r.get("missing_rate") for r in sub]),
                    "stft_tone_balance_median": nanmedian([r.get("stft_tone_signed_balance") for r in sub]),
                    "aa20_coverage_median": nanmedian([r.get("aa20_coverage") for r in sub]),
                    "dir20_coverage_median": nanmedian([r.get("dir20_coverage") for r in sub]),
                }
            )

    compact = []
    for f in feats:
        cf = {k: v for k, v in f.items() if k != "_series"}
        compact.append(cf)

    blocked = {
        "classification_accuracy_macroF1": "同日一类一文件，按文件留出会导致训练集缺类；禁止随机拆同文件重复",
        "B0_B1_T0_original": "原定义依赖 4 s 窗 / 10–20 s 段及跨会话分类，本批核心段时长与划分均不满足；未改原定义充数",
        "SVM": "无有效留出会话/留日划分；且当前环境未安装 sklearn",
        "DTW_nearest_neighbor": "无有效跨会话模板库与测试划分",
        "cross_day_confusion": "仅单日单人，不生成假混淆矩阵",
        "predictions_csv": "无可评估折，不生成假预测",
        "per_trial_Z": "无逐次确认静止参考",
        "independent_rest_eval": "文件静态段用于 Z_file 后无独立评价窗",
        "equal_duration_rhythm": "三类简单动作时长范围完全分离，等时长对照暂缺",
        "physical_direction_hit_rate": "无独立方向标定",
        "true_20Hz_measurement": "本批实测约 33.3 Hz，20 Hz 仅为模拟",
    }

    results = {
        "batch": index["summary"],
        "config": str(config_path),
        "command": "python notebooks/scripts/chFusion_ipt_low_rate_gestures.py --config " + str(config_path),
        "self_checks": checks,
        "file_audits": file_audits,
        "gesture_table": table,
        "trials": compact,
        "figures": figs,
        "blocked": blocked,
        "outputs": {
            "events_csv": str(events_csv),
            "features_csv": str(feat_csv),
            "predictions_csv": None,
        },
        "notes": [
            "主流程未做 unwrap；累计相位仅作对照。",
            "STFT 主瓣由原始 H 窗均值确定，不按去静态后最大值改选。",
            "20 Hz 结果是对约 33 Hz 原生记录的模拟，不是实测 20 Hz。",
            "分类验收全部阻塞，特征与质量检查已运行。",
        ],
    }
    out_json = report_dir / "ipt_low_rate_gestures_results.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("wrote", out_json)
    if not checks["pass"]:
        raise SystemExit("self checks failed")


if __name__ == "__main__":
    main()
