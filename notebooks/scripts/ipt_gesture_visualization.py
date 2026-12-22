"""Segment IPT seven-gesture recordings and plot per-gesture QC figures.

Labels come from config/ipt_gesture_manifest.json. Loading, slow-time
interpolation, IFFT and range-Doppler reuse ipt_range_time_movement.py
without modifying that file.

Usage
-----
    python notebooks/scripts/ipt_gesture_visualization.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ipt_range_time_movement as ipt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "config" / "ipt_gesture_manifest.json"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
SUMMARY_PATH = REPORT_DIR / "ipt_gesture_visualization_summary.json"

KNOWN_LABELS = {"action_start", "action_end", "external_spike"}
SPEC_FMAX_HZ = 8.0
DOPPLER_LIM_HZ = 2.5
RANGE_HALF_M = 6.0
PEAK_MIN_HZ = 0.05
# Short-time Doppler of the complex main-lobe bin. Window sets the resolution;
# nfft only interpolates the display axis.
STFT_NPERSEG = 32
STFT_NOVERLAP = 28
STFT_NFFT = 128
SPECTROGRAM_LIM_HZ = 8.0


def first_frame_t_dev_ms(path: Path) -> float:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record_type") == "frame":
                return float(rec["t_dev_ms"])
    raise RuntimeError(f"no frame in {path}")


def parse_action_pairs(events) -> tuple[list[dict], list[float], list[dict], list[dict]]:
    """Pair action_start with the next action_end. Spikes stay as boundaries.

    Times in the returned pairs and spikes are absolute device milliseconds.
    Consecutive starts drop the earlier start. Orphan ends are logged.
    """
    ordered = sorted(events, key=lambda ev: float(ev["nearest_t_dev_ms"]))
    pairs: list[dict] = []
    spikes: list[float] = []
    discarded: list[dict] = []
    unknown: list[dict] = []
    pending = None
    for ev in ordered:
        label = ev.get("label")
        t_ms = float(ev["nearest_t_dev_ms"])
        if label not in KNOWN_LABELS:
            unknown.append({"label": label, "t_ms": t_ms})
            continue
        if label == "external_spike":
            if pending is not None:
                discarded.append({"reason": "start_without_end_before_spike", "start_ms": pending})
                pending = None
            spikes.append(t_ms)
            continue
        if label == "action_start":
            if pending is not None:
                discarded.append({"reason": "consecutive_start", "start_ms": pending})
            pending = t_ms
            continue
        if pending is None:
            discarded.append({"reason": "orphan_end", "end_ms": t_ms})
        else:
            pairs.append({"start_ms": pending, "end_ms": t_ms})
            pending = None
    if pending is not None:
        discarded.append({"reason": "trailing_start", "start_ms": pending})
    return pairs, spikes, discarded, unknown


def group_by_spike_or_gap(
    pairs: list[dict], spikes_ms: list[float], gap_thr_s: float
) -> list[list[dict]]:
    """Split repetitions at an external spike or an end-to-start gap."""
    items: list[tuple] = [("pair", p["start_ms"], p) for p in pairs]
    items.extend(("spike", s, None) for s in spikes_ms)
    items.sort(key=lambda item: (item[1], 0 if item[0] == "spike" else 1))
    groups: list[list[dict]] = []
    current: list[dict] = []
    for kind, _t, pair in items:
        if kind == "spike":
            if current:
                groups.append(current)
                current = []
            continue
        if current:
            gap_s = (pair["start_ms"] - current[-1]["end_ms"]) / 1000.0
            if gap_s > gap_thr_s:
                groups.append(current)
                current = [pair]
            else:
                current.append(pair)
        else:
            current = [pair]
    if current:
        groups.append(current)
    return groups


def apply_manifest(groups: list[list[dict]], manifest_groups: list[dict]) -> tuple[list[dict], list[str]]:
    """Attach gesture names by file-local group order. Warn on count mismatch."""
    warnings: list[str] = []
    if len(groups) != len(manifest_groups):
        warnings.append(
            f"group count {len(groups)} != manifest {len(manifest_groups)}"
        )
    labeled = []
    n = max(len(groups), len(manifest_groups))
    for i in range(n):
        reps = groups[i] if i < len(groups) else []
        spec = manifest_groups[i] if i < len(manifest_groups) else None
        if spec is None:
            gesture = None
            expected = None
            warnings.append(f"extra group {i} has {len(reps)} reps and no manifest label")
        else:
            gesture = spec["gesture"]
            expected = int(spec["expected_reps"])
            if reps and len(reps) != expected:
                warnings.append(
                    f"{gesture}: parsed {len(reps)} reps, manifest expected {expected}"
                )
            if not reps:
                warnings.append(f"{gesture}: manifest group missing from parsed events")
        labeled.append(
            {
                "group_index": i,
                "gesture": gesture,
                "expected_reps": expected,
                "reps": reps,
            }
        )
    return labeled, warnings


def _finite_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "median": None, "std": None, "min": None, "max": None}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def spec_peak_hz(freq: np.ndarray, mag: np.ndarray) -> float:
    usable = freq >= PEAK_MIN_HZ
    if not np.any(usable):
        return float("nan")
    local = mag[usable]
    if not np.any(np.isfinite(local)) or float(np.nanmax(local)) <= 0:
        return float("nan")
    return float(freq[usable][int(np.nanargmax(local))])


def qc_metrics(result: dict) -> dict:
    freq = result["spec_freq"]
    df = float(freq[1] - freq[0]) if freq.size > 1 else float("nan")
    return {
        "range_static_m": float(result["range_static_m"]),
        "disp_rms_cm": float(result["disp_rms_cm"]),
        "disp_pp_cm": float(result["disp_pp_cm"]),
        "spec_peak_hz": spec_peak_hz(freq, result["spec_mag"]),
        "df_hz": df,
        "breath_band_ratio": float(result["breath_band_ratio"]),
        "motion_band_ratio": float(result["motion_band_ratio"]),
        "mti_bin_rms": float(result["z_mti_rms"]),
        "frac_dphi_near_nyquist": float(result["frac_dphi_near_nyquist"]),
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _file_tag(name: str) -> str:
    return Path(name).stem.split("_")[-1]


def process_repetition(t_u, h_u, start_s: float, end_s: float, pad_s: float, fs: float):
    t_lo = float(t_u[0])
    t_hi = float(t_u[-1])
    win_lo = max(t_lo, start_s - pad_s)
    win_hi = min(t_hi, end_s + pad_s)
    t_rel, h_seg = ipt.slice_time(t_u, h_u, win_lo, win_hi)
    result = ipt.process_segment(t_rel, h_seg, fs)
    # First-difference MTI on complex slow time. Prepend keeps the same length
    # as cir_mti so the existing time axis still applies.
    cir_diff, _ = ipt.range_profiles(np.diff(h_seg, axis=1, prepend=h_seg[:, :1]))
    result["cir_diff"] = cir_diff
    metrics = qc_metrics(result)
    metrics.update(
        {
            "start_s": start_s,
            "end_s": end_s,
            "window_lo_s": win_lo,
            "window_hi_s": win_hi,
            "duration_s": end_s - start_s,
            "n_samples": int(t_rel.size),
        }
    )
    return result, metrics


def _spectrum_db(result: dict) -> tuple[np.ndarray, np.ndarray]:
    mag = result["spec_mag"]
    db = 20.0 * np.log10(mag / (np.max(mag) + 1e-12) + 1e-12)
    return result["spec_freq"], db


def save_gesture_figure(
    gesture: str,
    file_tag: str,
    processed: list[dict],
    rep_index: int,
) -> Path:
    rep = processed[rep_index]
    result = rep["result"]
    centers = [p["metrics"]["range_static_m"] for p in processed if np.isfinite(p["metrics"]["range_static_m"])]
    center = float(np.median(centers)) if centers else float(result["range_static_m"])
    rmin, rmax = center - RANGE_HALF_M, center + RANGE_HALF_M

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    ax_spec, ax_static = axes[0]
    ax_rti, ax_rd = axes[1]

    for i, item in enumerate(processed):
        freq, db = _spectrum_db(item["result"])
        lw = 2.0 if i == rep_index else 1.0
        alpha = 1.0 if i == rep_index else 0.75
        ax_spec.plot(freq, db, lw=lw, alpha=alpha, label=f"重复 {i + 1}")
    ax_spec.axvspan(0.10, 0.40, color="#1f4e79", alpha=0.08)
    ax_spec.axvspan(0.50, 5.0, color="#e67e22", alpha=0.06)
    ax_spec.set_xlim(0, SPEC_FMAX_HZ)
    ax_spec.set_ylim(-40, 1)
    ax_spec.set_xlabel("频率 (Hz)")
    ax_spec.set_ylabel("各重复自行归一化 (dB)")
    ax_spec.set_title("位移谱叠加（粗线为代表性重复）")
    ax_spec.legend(loc="upper right", fontsize=8, ncol=2)

    for i, item in enumerate(processed):
        rr, mag = ipt.crop_range(item["result"]["rng"], item["result"]["static_mag"], rmin, rmax)
        db = ipt.db20(mag, floor_db=-40)
        lw = 2.0 if i == rep_index else 1.0
        alpha = 1.0 if i == rep_index else 0.45
        ax_static.plot(rr, db, lw=lw, alpha=alpha, label=f"重复 {i + 1}" if i == rep_index else None)
    ax_static.axvline(result["range_static_m"], color="#c0392b", ls="--", lw=0.8)
    ax_static.set_ylim(-40, 1)
    ax_static.set_xlabel("双程距离 (m)")
    ax_static.set_ylabel("归一化幅度 (dB)")
    ax_static.set_title(f"静态距离剖面（主瓣 {result['range_static_m']:.2f} m）")
    ax_static.legend(loc="upper right", fontsize=8)

    rr, mag = ipt.crop_range(result["rng"], np.abs(result["cir_mti"]), rmin, rmax)
    db = ipt.db20(mag, floor_db=-28)
    extent = [float(result["t_rel"][0]), float(result["t_rel"][-1]), float(rr[0]), float(rr[-1])]
    im_rti = ax_rti.imshow(
        db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=-28,
        vmax=0,
        interpolation="bilinear",
    )
    ax_rti.axhline(result["range_static_m"], color="cyan", lw=0.7, ls="--", alpha=0.85)
    ax_rti.set_xlabel("慢时间 (s)，窗内从 0 起算")
    ax_rti.set_ylabel("双程距离 (m)")
    ax_rti.set_title(f"range-time，重复 {rep_index + 1}")
    fig.colorbar(im_rti, ax=ax_rti, fraction=0.046, pad=0.04, label="dB")

    rr_rd, rd = ipt.crop_range(result["rng"], np.abs(result["rd"]), rmin, rmax)
    keep = (result["fd"] >= -DOPPLER_LIM_HZ) & (result["fd"] <= DOPPLER_LIM_HZ)
    fd = result["fd"][keep]
    rd = rd[:, keep]
    db_rd = ipt.db20(rd, floor_db=-28)
    extent_rd = [float(fd[0]), float(fd[-1]), float(rr_rd[0]), float(rr_rd[-1])]
    im_rd = ax_rd.imshow(
        db_rd,
        origin="lower",
        aspect="auto",
        extent=extent_rd,
        cmap="magma",
        vmin=-28,
        vmax=0,
        interpolation="nearest",
    )
    ax_rd.axhline(result["range_static_m"], color="cyan", lw=0.7, ls="--", alpha=0.85)
    ax_rd.axvline(0.0, color="w", lw=0.4, alpha=0.6)
    ax_rd.set_xlabel("多普勒 (Hz)")
    ax_rd.set_ylabel("双程距离 (m)")
    ax_rd.set_title(f"range-Doppler ±{DOPPLER_LIM_HZ:.1f} Hz，重复 {rep_index + 1}")
    fig.colorbar(im_rd, ax=ax_rd, fraction=0.046, pad=0.04, label="dB")

    fig.suptitle(f"{file_tag} · {gesture} · {len(processed)} 次重复", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIG_DIR / f"ipt_gesture_{file_tag}_{gesture}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def static_bin_mti(result: dict) -> np.ndarray:
    """Complex slow-time at the static peak, mean removed. Same series as z_mti_rms."""
    z = np.asarray(result["cir_mti"][int(result["i_static"])], dtype=np.complex128)
    return z - np.mean(z)


def signed_spectrogram(z: np.ndarray, fs: float):
    """STFT with negative frequencies kept. Sign is not calibrated to approach/recede."""
    nperseg = min(STFT_NPERSEG, int(z.size))
    if nperseg < 8:
        raise RuntimeError(f"segment too short for STFT: {z.size} samples")
    noverlap = min(STFT_NOVERLAP, nperseg - 1)
    nfft = max(STFT_NFFT, nperseg)
    freq, time_s, zxx = signal.stft(
        z,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        boundary=None,
        padded=False,
        detrend=False,
    )
    order = np.argsort(freq)
    return freq[order], time_s, zxx[order]


def _representative(row: dict) -> dict:
    return row["processed"][int(row["representative_rep_index"])]


def _gallery_range_window(rows: list[dict]) -> tuple[float, float]:
    centers = [_representative(row)["result"]["range_static_m"] for row in rows]
    center = float(np.median(centers))
    return center - RANGE_HALF_M, center + RANGE_HALF_M


def save_gallery_3x3(rows: list[dict], kind: str, fs: float) -> Path:
    """One panel per gesture, representative repetition only. Each panel is self-normalized."""
    if len(rows) != 9:
        raise RuntimeError(f"gallery expects 9 gestures, got {len(rows)}")
    rmin, rmax = _gallery_range_window(rows)
    t_max = max(float(_representative(row)["result"]["t_rel"][-1]) for row in rows)
    fig, axes = plt.subplots(3, 3, figsize=(12.4, 10.6), sharex=False, sharey=True)
    last_im = None
    for ax, row in zip(axes.ravel(), rows):
        result = _representative(row)["result"]
        rep_i = int(row["representative_rep_index"])
        n_reps = int(row["n_reps"])
        if kind == "spectrogram":
            freq, time_s, zxx = signed_spectrogram(static_bin_mti(result), fs)
            keep = (freq >= -SPECTROGRAM_LIM_HZ) & (freq <= SPECTROGRAM_LIM_HZ)
            freq, zxx = freq[keep], zxx[keep]
            db = ipt.db20(np.abs(zxx), floor_db=-28)
            extent = [float(time_s[0]), float(time_s[-1]), float(freq[0]), float(freq[-1])]
            last_im = ax.imshow(
                db, origin="lower", aspect="auto", extent=extent,
                cmap="magma", vmin=-28, vmax=0, interpolation="nearest",
            )
            ax.axhline(0.0, color="w", lw=0.4, alpha=0.7)
            ax.set_xlim(0.0, t_max)
            ax.set_ylim(-SPECTROGRAM_LIM_HZ, SPECTROGRAM_LIM_HZ)
        elif kind == "range_time":
            rr, mag = ipt.crop_range(result["rng"], np.abs(result["cir_mti"]), rmin, rmax)
            db = ipt.db20(mag, floor_db=-28)
            extent = [float(result["t_rel"][0]), float(result["t_rel"][-1]), float(rr[0]), float(rr[-1])]
            last_im = ax.imshow(
                db, origin="lower", aspect="auto", extent=extent,
                cmap="magma", vmin=-28, vmax=0, interpolation="bilinear",
            )
            ax.axhline(result["range_static_m"], color="cyan", lw=0.6, ls="--", alpha=0.85)
            ax.set_xlim(0.0, t_max)
        elif kind == "range_doppler":
            rr, rd = ipt.crop_range(result["rng"], np.abs(result["rd"]), rmin, rmax)
            keep = (result["fd"] >= -DOPPLER_LIM_HZ) & (result["fd"] <= DOPPLER_LIM_HZ)
            fd = result["fd"][keep]
            db = ipt.db20(rd[:, keep], floor_db=-28)
            extent = [float(fd[0]), float(fd[-1]), float(rr[0]), float(rr[-1])]
            last_im = ax.imshow(
                db, origin="lower", aspect="auto", extent=extent,
                cmap="magma", vmin=-28, vmax=0, interpolation="nearest",
            )
            ax.axhline(result["range_static_m"], color="cyan", lw=0.6, ls="--", alpha=0.85)
            ax.axvline(0.0, color="w", lw=0.4, alpha=0.55)
            ax.set_xlim(-DOPPLER_LIM_HZ, DOPPLER_LIM_HZ)
        else:
            raise RuntimeError(f"unknown gallery kind {kind}")
        ax.set_title(f"{row['gesture']}  ·  重复 {rep_i + 1}/{n_reps}", fontsize=10)

    xlabel = {
        "spectrogram": "慢时间 (s)",
        "range_time": "慢时间 (s)",
        "range_doppler": "多普勒 (Hz)",
    }[kind]
    ylabel = {
        "spectrogram": "多普勒 (Hz)",
        "range_time": "双程距离 (m)",
        "range_doppler": "双程距离 (m)",
    }[kind]
    title = {
        "spectrogram": (
            f"慢时间–有符号多普勒（主瓣 MTI 复数，Hann {STFT_NPERSEG} 点 / "
            f"{STFT_NPERSEG * ipt.DT_S:.2f} s，分辨率约 {1.0 / (STFT_NPERSEG * ipt.DT_S):.2f} Hz；"
            "正负号尚未标定靠近/远离）"
        ),
        "range_time": "时间–距离（MTI 后幅度，各格相对自身峰值；青线为静态主瓣）",
        "range_doppler": f"距离–多普勒（整段一次 FFT，±{DOPPLER_LIM_HZ:.1f} Hz；青线为静态主瓣）",
    }[kind]
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=11, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.95))
    cax = fig.add_axes([0.93, 0.12, 0.015, 0.72])
    fig.colorbar(last_im, cax=cax, label="相对该格峰值 (dB)")
    names = {
        "spectrogram": "ipt_gesture_gallery_spectrogram.png",
        "range_time": "ipt_gesture_gallery_range_time.png",
        "range_doppler": "ipt_gesture_gallery_range_doppler.png",
    }
    out = FIG_DIR / names[kind]
    fig.savefig(out)
    plt.close(fig)
    return out


def save_gallery_range_time_mti_compare(rows: list[dict], fs: float) -> Path:
    """9 rows × 2 columns: mean-subtraction MTI vs first-difference MTI."""
    del fs  # time axis comes from each repetition's t_rel
    if len(rows) != 9:
        raise RuntimeError(f"gallery expects 9 gestures, got {len(rows)}")
    rmin, rmax = _gallery_range_window(rows)
    t_max = max(float(_representative(row)["result"]["t_rel"][-1]) for row in rows)
    fig, axes = plt.subplots(9, 2, figsize=(10.6, 22.4), sharex=False, sharey=True)
    last_im = None
    col_titles = ("减均值 MTI", "一阶差分 MTI")
    for row_i, row in enumerate(rows):
        result = _representative(row)["result"]
        if "cir_diff" not in result:
            raise RuntimeError(f"{row['gesture']}: cir_diff missing from representative repetition")
        if not np.all(np.isfinite(result["cir_mti"])) or not np.all(np.isfinite(result["cir_diff"])):
            raise RuntimeError(f"{row['gesture']}: non-finite values in MTI range-time")
        if result["cir_diff"].shape != result["cir_mti"].shape:
            raise RuntimeError(
                f"{row['gesture']}: cir_diff shape {result['cir_diff'].shape} "
                f"!= cir_mti shape {result['cir_mti'].shape}"
            )
        rep_i = int(row["representative_rep_index"])
        n_reps = int(row["n_reps"])
        panels = (result["cir_mti"], result["cir_diff"])
        for col_i, cir in enumerate(panels):
            ax = axes[row_i, col_i]
            rr, mag = ipt.crop_range(result["rng"], np.abs(cir), rmin, rmax)
            db = ipt.db20(mag, floor_db=-28)
            extent = [
                float(result["t_rel"][0]),
                float(result["t_rel"][-1]),
                float(rr[0]),
                float(rr[-1]),
            ]
            last_im = ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="magma",
                vmin=-28,
                vmax=0,
                interpolation="bilinear",
            )
            ax.axhline(result["range_static_m"], color="cyan", lw=0.6, ls="--", alpha=0.85)
            ax.set_xlim(0.0, t_max)
            ax.set_title(
                f"{row['gesture']}  ·  重复 {rep_i + 1}/{n_reps}  ·  {col_titles[col_i]}",
                fontsize=10,
            )
            if col_i == 0:
                ax.set_ylabel("双程距离 (m)")
            if row_i == 8:
                ax.set_xlabel("慢时间 (s)")
    fig.suptitle(
        "时间–距离：减均值 MTI（左）vs 一阶差分 MTI（右）；各格相对自身峰值；青线为静态主瓣",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.985))
    cax = fig.add_axes([0.93, 0.12, 0.015, 0.76])
    fig.colorbar(last_im, cax=cax, label="相对该格峰值 (dB)")
    out = FIG_DIR / "ipt_gesture_gallery_range_time_mti_compare.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def save_cross_spectrum(gesture_rows: list[dict]) -> Path:
    """One normalized spectrum per gesture: median of per-rep peak-normalized shapes."""
    grid = np.linspace(0.0, SPEC_FMAX_HZ, 321)
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    for row in gesture_rows:
        curves = []
        for item in row["processed"]:
            freq, mag = item["result"]["spec_freq"], item["result"]["spec_mag"]
            norm = mag / (np.max(mag) + 1e-12)
            curves.append(np.interp(grid, freq, norm))
        if not curves:
            continue
        med = np.median(np.vstack(curves), axis=0)
        db = 20.0 * np.log10(med / (np.max(med) + 1e-12) + 1e-12)
        ax.plot(grid, db, lw=1.5, label=row["gesture"])
    ax.axvspan(0.10, 0.40, color="#1f4e79", alpha=0.08)
    ax.axvspan(0.50, 5.0, color="#e67e22", alpha=0.06)
    ax.set_xlim(0, SPEC_FMAX_HZ)
    ax.set_ylim(-30, 1)
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("组内中位谱，各自归一化 (dB)")
    ax.set_title("九个手势的位移谱中位形状")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    out = FIG_DIR / "ipt_gesture_cross_spectrum.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def visualize_file(entry: dict, data_dir: Path, gap_thr_s: float, pad_s: float) -> dict:
    path = data_dir / entry["file"]
    t_s, h, events = ipt.load_ipt(path)
    t0 = first_frame_t_dev_ms(path)
    t_u, h_u = ipt.interpolate_slow_time(t_s, h)
    fs = 1.0 / ipt.DT_S
    pairs, spikes, discarded, unknown = parse_action_pairs(events)
    rel_pairs = [
        {
            "start_s": (p["start_ms"] - t0) / 1000.0,
            "end_s": (p["end_ms"] - t0) / 1000.0,
            "start_ms": p["start_ms"],
            "end_ms": p["end_ms"],
        }
        for p in pairs
    ]
    groups = group_by_spike_or_gap(rel_pairs, spikes, gap_thr_s)
    labeled, warnings = apply_manifest(groups, entry["groups"])
    for item in discarded:
        warnings.append(f"discarded event: {item}")
    for item in unknown:
        warnings.append(f"unknown label: {item}")

    gestures = []
    for group in labeled:
        processed = []
        failures = []
        for rep_i, rep in enumerate(group["reps"]):
            try:
                result, metrics = process_repetition(
                    t_u, h_u, rep["start_s"], rep["end_s"], pad_s, fs
                )
            except Exception as exc:  # per-rep QC must not abort the file
                failures.append({"rep_index": rep_i, "error": str(exc), "start_s": rep["start_s"], "end_s": rep["end_s"]})
                continue
            metrics["rep_index"] = rep_i
            nan_fields = [k for k, v in metrics.items() if isinstance(v, float) and not np.isfinite(v)]
            if nan_fields:
                warnings.append(f"{group['gesture']} rep {rep_i}: NaN in {nan_fields}")
            processed.append({"result": result, "metrics": metrics})
        if failures:
            warnings.append(f"{group['gesture']}: {len(failures)} reps failed to process")

        figure = None
        rep_index = None
        if processed and group["gesture"]:
            rep_index = len(processed) // 2
            figure = save_gesture_figure(group["gesture"], _file_tag(entry["file"]), processed, rep_index)

        metric_rows = [p["metrics"] for p in processed]
        gestures.append(
            {
                "group_index": group["group_index"],
                "gesture": group["gesture"],
                "expected_reps": group["expected_reps"],
                "n_reps": len(processed),
                "n_failed": len(failures),
                "failures": failures,
                "representative_rep_index": rep_index,
                "figure": None if figure is None else str(figure.relative_to(ROOT)).replace("\\", "/"),
                "spec_peak_hz": _finite_stats([m["spec_peak_hz"] for m in metric_rows]),
                "breath_band_ratio": _finite_stats([m["breath_band_ratio"] for m in metric_rows]),
                "motion_band_ratio": _finite_stats([m["motion_band_ratio"] for m in metric_rows]),
                "mti_bin_rms": _finite_stats([m["mti_bin_rms"] for m in metric_rows]),
                "disp_rms_cm": _finite_stats([m["disp_rms_cm"] for m in metric_rows]),
                "range_static_m": _finite_stats([m["range_static_m"] for m in metric_rows]),
                "reps": metric_rows,
                "processed": processed,
            }
        )

    return {
        "file": entry["file"],
        "n_frames": int(h.shape[1]),
        "duration_s": float(t_s[-1] - t_s[0]),
        "n_pairs": len(pairs),
        "n_spikes": len(spikes),
        "n_groups": len(groups),
        "warnings": warnings,
        "gestures": gestures,
    }


def visualize_gestures(manifest_path: Path = MANIFEST_PATH) -> dict:
    ipt.setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    peak_check = ipt.self_check_range_axis()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_dir = ROOT / manifest["data_dir"]
    gap_thr_s = float(manifest.get("gap_thr_s", 10.0))
    pad_s = float(manifest.get("pad_s", 0.5))

    files = []
    for entry in manifest["files"]:
        print(f"== {entry['file']}")
        files.append(visualize_file(entry, data_dir, gap_thr_s, pad_s))
        for gesture in files[-1]["gestures"]:
            peak = gesture["spec_peak_hz"]
            print(
                f"  {gesture['gesture']}: reps {gesture['n_reps']}/{gesture['expected_reps']}  "
                f"peak_med={peak['median']} Hz  spread={None if peak['min'] is None else peak['max'] - peak['min']:.3f}  "
                f"motion={gesture['motion_band_ratio']['median']}"
            )
        for warning in files[-1]["warnings"]:
            print("  WARN", warning)

    cross_rows = []
    for file_row in files:
        for gesture in file_row["gestures"]:
            if gesture["processed"]:
                cross_rows.append(gesture)
    cross_path = save_cross_spectrum(cross_rows)
    fs = 1.0 / ipt.DT_S
    gallery_paths = [
        save_gallery_3x3(cross_rows, kind, fs)
        for kind in ("spectrogram", "range_time", "range_doppler")
    ]
    gallery_paths.append(save_gallery_range_time_mti_compare(cross_rows, fs))

    summary_files = []
    figures = [str(cross_path.relative_to(ROOT)).replace("\\", "/")]
    figures.extend(str(path.relative_to(ROOT)).replace("\\", "/") for path in gallery_paths)
    for file_row in files:
        gestures_out = []
        for gesture in file_row["gestures"]:
            if gesture["figure"]:
                figures.append(gesture["figure"])
            item = {k: v for k, v in gesture.items() if k != "processed"}
            gestures_out.append(item)
        summary_files.append({k: v for k, v in file_row.items() if k != "gestures"} | {"gestures": gestures_out})

    summary = {
        "manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "data_dir": manifest["data_dir"],
        "gap_thr_s": gap_thr_s,
        "pad_s": pad_s,
        "dt_s": ipt.DT_S,
        "fs_hz": 1.0 / ipt.DT_S,
        "range_window": "per-gesture median static peak ± 6 m",
        "representative_rule": "time-order median repetition, index n//2",
        "spec_peak_rule": "argmax of displacement spectrum for f >= 0.05 Hz",
        "spectrogram": {
            "input": "cir_mti at the static-peak bin, mean removed",
            "window": "hann",
            "nperseg": STFT_NPERSEG,
            "noverlap": STFT_NOVERLAP,
            "nfft": STFT_NFFT,
            "window_s": STFT_NPERSEG * ipt.DT_S,
            "resolution_hz": 1.0 / (STFT_NPERSEG * ipt.DT_S),
            "display_hz": [-SPECTROGRAM_LIM_HZ, SPECTROGRAM_LIM_HZ],
            "sign_calibrated": False,
        },
        "self_check_peak_m": peak_check,
        "figures": figures,
        "files": summary_files,
    }
    SUMMARY_PATH.write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("wrote", SUMMARY_PATH)
    return summary


if __name__ == "__main__":
    visualize_gestures()
