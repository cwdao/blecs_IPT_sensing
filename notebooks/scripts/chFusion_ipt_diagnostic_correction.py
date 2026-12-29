"""Unified IPT diagnostic correction runner for batch ipt_20261223.

Does not overwrite December 23 reports, JSON, CSV, NPZ or PNG files.

Usage
-----
    python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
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
from ble_analysis.ipt_amp_phase import iqr, nanmedian, valid_tones  # noqa: E402
from ble_analysis.ipt_batch import (  # noqa: E402
    N_GRID,
    STRUCTURAL_GAP,
    build_batch_index,
    json_ready,
    slice_mask,
    write_events_csv,
)
from ble_analysis.ipt_diagnostic_correction import (  # noqa: E402
    TONES,
    artifacts_unchanged,
    choose_main_lobe_fixed,
    continuous_segments,
    d_rotation_pairs,
    decompose_origin_pairs,
    first_difference_from_pairs,
    fixed_aperture_for_window,
    four_seg_progress,
    lock_artifacts,
    longest_phase_run,
    origin_series,
    range_profiles_fixed,
    resample_segment_three_ways,
    run_self_checks,
    sampling_params,
    series_features,
    static_reference,
    strict_pair_table,
    summarize_energy_rotation,
    tone_stft_features,
    trial_mean_reference,
    trial_median_dt_ms,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

ORIGINS = ("H", "M", "Z_file", "Z_file_unraised", "Z")
FEATURE_REPS = ("H", "M", "Z_file", "D")
PREFIX = "ipt_diagnostic_correction"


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


def old_artifact_paths(root: Path) -> list[Path]:
    reports = root / "outputs" / "reports"
    figures = root / "outputs" / "figures"
    names = [
        reports / "ipt_amp_phase_results.json",
        reports / "ipt_amp_phase_trials.csv",
        reports / "ipt_amp_phase_pairs.npz",
        reports / "ipt_low_rate_gestures_results.json",
        reports / "ipt_low_rate_gestures_features.csv",
        reports / "ipt_20261223_doppler_gallery_summary.json",
        reports / "ipt_20261223_events.csv",
        root / "docs" / "reports" / "ipt_amp_phase_report.md",
        root / "docs" / "reports" / "ipt_low_rate_gestures_report.md",
    ]
    names.extend(sorted(figures.glob("ipt_amp_phase_*.png")))
    names.extend(sorted(figures.glob("ipt_low_rate_gestures_*.png")))
    names.extend(sorted(figures.glob("ipt_20261223_*.png")))
    return names


def centers_for_file(audited: dict, median_dt_ms: float) -> dict:
    raw = audited["raw"]
    out = {
        "H": {"center": None, "ok": None, "note": "origin_zero", "available": True},
        "Z": {"center": None, "ok": None, "note": "per_trial_Z_missing_no_confirmed_rest", "available": False},
    }
    zf = audited.get("z_file_static")
    if zf is not None:
        ref = static_reference(raw["h"], raw["valid"], raw["t_dev_ms"], zf["start_ms"], zf["end_ms"], median_dt_ms)
        out["Z_file"] = {
            "center": ref["center"],
            "ok": ref["ok"],
            "note": f"file_static:{audited.get('z_file_role')}",
            "available": True,
            "ref": ref,
            "start_ms": zf["start_ms"],
            "end_ms": zf["end_ms"],
        }
    else:
        out["Z_file"] = {"center": None, "ok": None, "note": "no_file_static", "available": False}
    unraised = next((st for st in audited["statics"] if st.get("role") == "未抬手"), None)
    if unraised is not None:
        ref = static_reference(
            raw["h"], raw["valid"], raw["t_dev_ms"], unraised["start_ms"], unraised["end_ms"], median_dt_ms
        )
        out["Z_file_unraised"] = {
            "center": ref["center"],
            "ok": ref["ok"],
            "note": "file_static:未抬手",
            "available": True,
            "ref": ref,
            "start_ms": unraised["start_ms"],
            "end_ms": unraised["end_ms"],
        }
    else:
        out["Z_file_unraised"] = {"center": None, "ok": None, "note": "no_unraised_static", "available": False}
    return out


def scan_saturation(h: np.ndarray, valid: np.ndarray) -> dict:
    m = valid & np.isfinite(h.real)
    if not np.any(m):
        return {"max_abs_I": None, "max_abs_Q": None, "range": "[待确认]"}
    return {
        "max_abs_I": float(np.max(np.abs(h.real[m]))),
        "max_abs_Q": float(np.max(np.abs(h.imag[m]))),
        "range": "[待确认]",
        "note": "日志未给出饱和量程，仅记录观测到的最大 |I|/|Q|",
    }


def process_trial(audited: dict, trial: dict, centers: dict, median_dt_ms: float) -> dict:
    raw = audited["raw"]
    h, valid, t = raw["h"], raw["valid"], raw["t_dev_ms"]
    reset = audited["reset_flags"]
    start_ms, end_ms = trial["start_ms"], trial["end_ms"]
    pairs = strict_pair_table(t, valid, h, reset, start_ms, end_ms, median_dt_ms)
    m_ref = trial_mean_reference(h, valid, t, start_ms, end_ms)
    d, d_valid, d_tmid = first_difference_from_pairs(h, pairs)
    d_rot = d_rotation_pairs(pairs, d_valid)

    origin_pack = {}
    series = {}
    for origin in ORIGINS:
        if origin == "M":
            center, ok, note, available = m_ref["center"], m_ref["ok"], "trial_core_complex_mean", True
        elif origin == "H":
            center, ok, note, available = None, None, "origin_zero", True
        else:
            pack = centers[origin]
            center, ok, note, available = pack.get("center"), pack.get("ok"), pack.get("note"), pack.get("available")
        if not available:
            origin_pack[origin] = {"available": False, "note": note}
            continue
        x, v = origin_series(h, valid, center, ok)
        dec = decompose_origin_pairs(x, v, h, valid, pairs)
        own = summarize_energy_rotation(dec, dec["energy_ok"], dec["dir_ok"])
        origin_pack[origin] = {
            "available": True,
            "note": note,
            "dec": dec,
            "own": own,
            "center": center,
            "ok": ok,
        }
        series[origin] = (x, v)

    series["D"] = (d, d_valid)

    # common masks among H / M / Z_file
    common = {}
    present = [o for o in ("H", "M", "Z_file") if origin_pack.get(o, {}).get("available")]
    if len(present) >= 2:
        e_mask = origin_pack[present[0]]["dec"]["energy_ok"].copy()
        d_mask = origin_pack[present[0]]["dec"]["dir_ok"].copy()
        for o in present[1:]:
            e_mask &= origin_pack[o]["dec"]["energy_ok"]
            d_mask &= origin_pack[o]["dec"]["dir_ok"]
        for o in present:
            common[o] = summarize_energy_rotation(origin_pack[o]["dec"], e_mask, d_mask)
        common["energy_mask_n"] = int(e_mask[TONES].sum())
        common["dir_mask_n"] = int(d_mask[TONES].sum())
        common["origins"] = present
    pairwise = {}
    if origin_pack.get("H", {}).get("available"):
        for o in ("M", "Z_file"):
            if not origin_pack.get(o, {}).get("available"):
                continue
            e_mask = origin_pack["H"]["dec"]["energy_ok"] & origin_pack[o]["dec"]["energy_ok"]
            d_mask = origin_pack["H"]["dec"]["dir_ok"] & origin_pack[o]["dec"]["dir_ok"]
            pairwise[f"H_vs_{o}"] = {
                "H": summarize_energy_rotation(origin_pack["H"]["dec"], e_mask, d_mask),
                o: summarize_energy_rotation(origin_pack[o]["dec"], e_mask, d_mask),
                "energy_mask_n": int(e_mask[TONES].sum()),
                "dir_mask_n": int(d_mask[TONES].sum()),
            }

    # D energy/rotation using D pair table: D samples sit on i1
    d_pairs_ok = pairs["tone_ok"]
    d_et = np.full((N_GRID, pairs["i0"].size), np.nan)
    d_dir = np.zeros((N_GRID, max(pairs["i0"].size - 1, 0)), dtype=bool)
    # features
    features = {}
    win_idx = pairs["win_idx"]
    aperture_trial = fixed_aperture_for_window(valid, win_idx)
    lobe = choose_main_lobe_fixed(h, aperture_trial, win_idx)
    for name in FEATURE_REPS:
        x, v = series[name]
        if name == "D":
            t_use = d_tmid
        else:
            t_use = t
        amp_seg = []
        energy_seg = []
        signed = []
        unsigned = []
        iq20 = []
        phase_ok = 0
        phase_dur = []
        stft_ok = 0
        stft_bal = []
        stft_valid_win = 0
        stft_cand_win = 0
        samp_rows = []
        cover = []
        for k in TONES:
            if name == "D":
                tw = t_use[win_idx]
                xx = x[k, win_idx]
                vv = v[k, win_idx]
            else:
                tw = t[win_idx]
                xx = x[k, win_idx]
                vv = v[k, win_idx]
            cover.append(float(np.mean(vv)) if vv.size else 0.0)
            amp = np.where(vv, np.abs(xx), np.nan)
            energy = np.where(vv, np.abs(xx) ** 2, np.nan)
            amp_seg.append(four_seg_progress(tw, amp, start_ms, end_ms))
            energy_seg.append(four_seg_progress(tw, energy, start_ms, end_ms))
            iq20.append(
                {
                    "I": four_seg_progress(tw, np.where(vv, xx.real, np.nan), start_ms, end_ms)["progress20"],
                    "Q": four_seg_progress(tw, np.where(vv, xx.imag, np.nan), start_ms, end_ms)["progress20"],
                }
            )
            # rotation
            if name == "D":
                num_s = num_u = den = 0.0
                n_ok = 0
                for j in range(max(pairs["i0"].size - 1, 0)):
                    if not d_rot[k, j]:
                        continue
                    i_a = int(pairs["i1"][j])
                    i_b = int(pairs["i1"][j + 1])
                    xa, xb = x[k, i_a], x[k, i_b]
                    q = xb * np.conjugate(xa)
                    mag = np.abs(q)
                    if mag <= 0:
                        continue
                    dlt = np.angle(q)
                    if abs(dlt) >= 0.9 * np.pi:
                        continue
                    num_s += float(np.imag(q))
                    num_u += float(np.abs(np.imag(q)))
                    den += float(mag)
                    n_ok += 1
                signed.append((num_s / den) if den > 0 else None)
                unsigned.append((num_u / den) if den > 0 else None)
            else:
                if origin_pack.get(name, {}).get("available"):
                    signed.append(
                        None
                        if not np.isfinite(origin_pack[name]["own"]["signed_tone"][k])
                        else float(origin_pack[name]["own"]["signed_tone"][k])
                    )
                    # unsigned from own pack not stored per tone; recompute quickly
                    dec = origin_pack[name]["dec"]
                    m = dec["dir_ok"][k]
                    if np.any(m):
                        qq = dec["q"][k, m]
                        den = float(np.sum(np.abs(qq)))
                        unsigned.append(float(np.sum(np.abs(np.imag(qq))) / den) if den > 0 else None)
                    else:
                        unsigned.append(None)
                else:
                    signed.append(None)
                    unsigned.append(None)
            ph = longest_phase_run(t if name != "D" else np.where(np.isfinite(d_tmid), d_tmid, t), x[k], v[k], reset, median_dt_ms, win_idx)
            if ph.get("valid"):
                phase_ok += 1
                if ph.get("duration_s") is not None:
                    phase_dur.append(ph["duration_s"] / max(trial["duration_s"], 1e-9))
            y_stft = np.where(v[k], x[k], np.nan + 1j * np.nan)
            st = tone_stft_features(t if name != "D" else np.where(np.isfinite(d_tmid), d_tmid, t), y_stft, v[k], reset, win_idx, median_dt_ms)
            w = st["windows"]["w0p5"]
            stft_cand_win += w["n_candidate"]
            stft_valid_win += w["n_valid"]
            if w.get("summary") and w["summary"].get("signed_balance") is not None:
                stft_ok += 1
                stft_bal.append(w["summary"]["signed_balance"])
            segs = continuous_segments(t if name != "D" else np.where(np.isfinite(d_tmid), d_tmid, t), v[k], reset, median_dt_ms, win_idx)
            for a, b in segs:
                samp = resample_segment_three_ways(
                    t if name != "D" else np.where(np.isfinite(d_tmid), d_tmid, t),
                    np.where(v[k], x[k], np.nan + 1j * np.nan),
                    a,
                    b,
                    start_ms,
                    median_dt_ms,
                )
                row = {
                    "tone": int(k),
                    "i0": int(a),
                    "i1": int(b),
                    "eligible": samp["eligible"],
                    "reason": samp["reason"],
                    "rate_hz": samp["rate_hz"],
                    "duration_s": samp["duration_s"],
                    "n_native": samp["n_native"],
                }
                if samp["eligible"]:
                    t_common_a = float(samp["t_target"][0] * 1000.0)
                    t_common_b = float(samp["t_target"][-1] * 1000.0)
                    row["native"] = series_features(samp["native"]["t"], samp["native"]["y"], start_ms, end_ms)
                    row["antialias"] = series_features(samp["antialias"]["t"], samp["antialias"]["y"], start_ms, end_ms)
                    row["direct"] = series_features(samp["direct"]["t"], samp["direct"]["y"], start_ms, end_ms)
                    row["direct_n_miss"] = samp["direct"]["n_miss"]
                    row["t_common_start_ms"] = t_common_a
                    row["t_common_end_ms"] = t_common_b
                samp_rows.append(row)
        # Uniform four-seg: first average tones at each time, then four-seg
        if win_idx.size:
            amp_u = []
            t_u = t[win_idx] if name != "D" else d_tmid[win_idx]
            for fi in win_idx:
                vals = [np.abs(x[k, fi]) for k in TONES if v[k, fi] and np.isfinite(x[k, fi].real)]
                amp_u.append(float(np.mean(vals)) if vals else np.nan)
            uniform_four = four_seg_progress(t_u, np.asarray(amp_u), start_ms, end_ms)
        else:
            uniform_four = None
        features[name] = {
            "coverage_median": nanmedian(cover),
            "amp_seg_tone_median": [
                nanmedian([row["four_seg"][i]["mean"] for row in amp_seg]) for i in range(4)
            ],
            "energy_seg_tone_median": [
                nanmedian([row["four_seg"][i]["mean"] for row in energy_seg]) for i in range(4)
            ],
            "uniform_four_after_tone_mean": uniform_four,
            "signed_uniform": nanmedian([s for s in signed if s is not None]) if any(s is not None for s in signed) else None,
            "unsigned_uniform": nanmedian([s for s in unsigned if s is not None]) if any(s is not None for s in unsigned) else None,
            "signed_mean": float(np.mean([s for s in signed if s is not None])) if any(s is not None for s in signed) else None,
            "phase_tone_ok": phase_ok,
            "phase_coverage_old_def": phase_ok / max(len(TONES), 1),
            "phase_duration_frac_median": nanmedian(phase_dur),
            "stft_tone_ok": stft_ok,
            "stft_signed_balance": float(np.mean(stft_bal)) if stft_bal else None,
            "stft_valid_windows": stft_valid_win,
            "stft_candidate_windows": stft_cand_win,
            "stft_window_coverage": (stft_valid_win / stft_cand_win) if stft_cand_win else None,
            "sampling_rows": samp_rows,
            "iq20": iq20,
            "n_seg_eligible": int(sum(1 for r in samp_rows if r["eligible"])),
            "n_seg_total": len(samp_rows),
        }

    # main-lobe STFT: each analysis window uses its own fixed aperture; do not concatenate
    from ble_analysis.ipt_diagnostic_correction import map_segment_native, stft_full_windows

    lobe_stft = {
        "available": False,
        "reason": "no_full_window_with_fixed_aperture",
        "trial_aperture_n": int(aperture_trial[TONES].sum()),
        "n_valid": 0,
        "n_candidate": 0,
        "aperture_sizes": [],
        "note": "逐分析窗固定孔径；不同孔径窗分列，不拼接成整段轨迹",
    }
    fs = 1000.0 / median_dt_ms
    nper = int(round(0.5 * fs))
    hop = max(int(round(0.1 * fs)), 1)
    if win_idx.size >= nper:
        bals = []
        for s in range(0, win_idx.size - nper + 1, hop):
            widx = win_idx[s : s + nper]
            lobe_stft["n_candidate"] += 1
            ap = fixed_aperture_for_window(valid, widx)
            n_ap = int(ap[TONES].sum())
            lobe_stft["aperture_sizes"].append(n_ap)
            if n_ap < 3:
                continue
            lobe_bin = choose_main_lobe_fixed(h, ap, widx)
            if lobe_bin is None:
                continue
            lobe_series = np.zeros(nper, dtype=np.complex128)
            ok = True
            for j, fi in enumerate(widx):
                if not np.all(valid[ap, fi]):
                    ok = False
                    break
                frame = np.zeros(N_GRID, dtype=np.complex128)
                frame[ap] = h[ap, fi]
                cir, _ = range_profiles_fixed(frame[:, None], ap)
                lobe_series[j] = cir[lobe_bin, 0]
            if not ok:
                continue
            mapped = map_segment_native(t[widx], lobe_series, 0, nper, fs)
            if mapped is None:
                continue
            st05 = stft_full_windows(mapped[0], mapped[1], fs, 0.5, 0.1)
            if st05.get("summary") and st05["summary"].get("signed_balance") is not None:
                lobe_stft["n_valid"] += 1
                bals.append(st05["summary"]["signed_balance"])
        if lobe_stft["n_valid"] > 0:
            lobe_stft["available"] = True
            lobe_stft["reason"] = None
            lobe_stft["signed_balance"] = float(np.mean(bals))
            lobe_stft["aperture_n_median"] = float(np.median(lobe_stft["aperture_sizes"])) if lobe_stft["aperture_sizes"] else None

    # reject reason counts
    reason_counts = Counter()
    for k in TONES:
        for j in range(pairs["i0"].size):
            reason_counts[str(pairs["tone_reason"][k, j])] += 1
    time_reason_counts = Counter(str(x) for x in pairs["time_reason"])

    zf = centers.get("Z_file") or {}
    ref_gap = None
    if zf.get("end_ms") is not None:
        ref_gap = (start_ms - float(zf["end_ms"])) / 1000.0

    identity_pass = all(
        origin_pack[o]["dec"]["identity"]["pass"] for o in origin_pack if origin_pack[o].get("available")
    )
    return {
        "trial": trial,
        "pairs": pairs,
        "origins": origin_pack,
        "common": common,
        "pairwise": pairwise,
        "features": features,
        "series": series,
        "d_tmid": d_tmid,
        "m_ref": m_ref,
        "lobe_stft": lobe_stft,
        "aperture_n": int(aperture_trial[TONES].sum()),
        "reason_counts": dict(reason_counts),
        "time_reason_counts": dict(time_reason_counts),
        "ref_gap_s": ref_gap,
        "trial_median_dt_ms": trial_median_dt_ms(t, start_ms, end_ms),
        "session_median_dt_ms": median_dt_ms,
        "identity_pass": identity_pass,
        "n_outside_endpoint_pairs": int(pairs["edge_i0"].size),
        "bound_ok": pairs["bound_ok"],
    }


def compact_own(own: dict) -> dict:
    skip = {"rA_tone", "rP_tone", "signed_tone", "n_energy_tone", "n_dir_tone"}
    return {k: v for k, v in own.items() if k not in skip}


def write_csv(path: Path, rows: list[dict], lead: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    if lead:
        keys = lead + [k for k in keys if k not in lead]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_all(index, processed, fig_dir: Path) -> list[str]:
    paths = []
    # sampling / gaps
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.4), sharex=True)
    for audited in index["files"]:
        per = audited["revisit"]["per_tone"]
        tones = [p["tone"] for p in per if not p["structural_gap"]]
        cov = [p["coverage"] for p in per if not p["structural_gap"]]
        rev = [p["revisit_median_ms"] for p in per if not p["structural_gap"]]
        axes[0].plot(tones, cov, marker=".", lw=1, label=audited["file_spec"]["gesture"])
        axes[1].plot(tones, rev, marker=".", lw=1, label=audited["file_spec"]["gesture"])
    axes[0].set_ylabel("覆盖率")
    axes[0].set_title("修正诊断 · 逐 tone 覆盖率（帧时间近似）")
    axes[1].set_ylabel("重访间隔中位 / ms")
    axes[1].set_xlabel("物理频点")
    axes[1].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_revisit.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # duration
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    gestures = []
    for item in processed:
        g = item["trial"]["gesture"]
        if g not in gestures:
            gestures.append(g)
    data = [[it["trial"]["duration_s"] for it in processed if it["trial"]["gesture"] == g] for g in gestures]
    ax.boxplot(data, tick_labels=gestures)
    ax.set_ylabel("核心段时长 / s")
    ax.set_title("修正诊断 · 各类动作标记时长（单日一类一文件）")
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_duration.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # signed rotation H vs Z_file own and common
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    x = np.arange(len(gestures))
    width = 0.35
    h_vals, z_vals = [], []
    for g in gestures:
        hs = [it["origins"]["H"]["own"]["signed_uniform"] for it in processed if it["trial"]["gesture"] == g and it["origins"]["H"].get("available")]
        zs = [
            it["common"].get("Z_file", {}).get("signed_uniform")
            for it in processed
            if it["trial"]["gesture"] == g and it.get("common")
        ]
        h_vals.append(nanmedian([v for v in hs if v is not None]))
        z_vals.append(nanmedian([v for v in zs if v is not None]))
    ax.bar(x - width / 2, [0 if v is None else v for v in h_vals], width, label="H 自身掩码")
    ax.bar(x + width / 2, [0 if v is None else v for v in z_vals], width, label="Z_file 共同方向掩码")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(gestures, rotation=20)
    ax.set_ylabel("有符号旋向")
    ax.set_title("修正诊断 · 有符号旋向（相对符号，未标定靠近/远离）")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_signed_rotation.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # figure 5 style: rA and mean ET
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for origin, marker in (("H", "o"), ("M", "s"), ("Z_file", "^")):
        xs, ya, ye = [], [], []
        for g in gestures:
            rows = [it for it in processed if it["trial"]["gesture"] == g and it.get("common") and origin in it["common"]]
            ya.append(nanmedian([r["common"][origin]["rA_uniform"] for r in rows]))
            ye.append(nanmedian([r["common"][origin]["mean_ET_per_pair"] for r in rows]))
            xs.append(g)
        axes[0].plot(xs, ya, marker=marker, label=origin)
        axes[1].plot(xs, ye, marker=marker, label=origin)
    axes[0].set_ylabel("共同能量掩码 Uniform r_A")
    axes[0].set_title("图5修正 · 径向占比")
    axes[1].set_ylabel("每帧对平均 E_T")
    axes[1].set_title("图5修正 · 差分总量")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_figure5_common_mask.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # reference gap scatter
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for g in gestures:
        xs, ys = [], []
        for it in processed:
            if it["trial"]["gesture"] != g or it["ref_gap_s"] is None:
                continue
            if not it.get("pairwise") or "H_vs_M" not in it["pairwise"]:
                continue
            h = it["pairwise"]["H_vs_M"]["H"]["rA_uniform"]
            m = it["pairwise"]["H_vs_M"]["M"]["rA_uniform"]
            if h is None or m is None:
                continue
            xs.append(it["ref_gap_s"])
            ys.append((m - h) * 100.0)
        ax.scatter(xs, ys, label=g)
    ax.set_xlabel("文件参考结束到动作开始 / s")
    ax.set_ylabel("共同掩码 r_A(M)−r_A(H) / 百分点")
    ax.set_title("修正诊断 · 参考间隔与原点占比差（不作漂移断言）")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_reference_gap.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # STFT coverage: tone support is the honest denominator
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    tone_ok, win_n = [], []
    for g in gestures:
        tone_ok.append(nanmedian([it["features"]["H"]["stft_tone_ok"] for it in processed if it["trial"]["gesture"] == g]))
        win_n.append(nanmedian([it["features"]["H"]["stft_valid_windows"] for it in processed if it["trial"]["gesture"] == g]))
    axes[0].bar(gestures, [0 if v is None else v for v in tone_ok])
    axes[0].set_ylabel("至少 1 个完整 0.5 s 窗的 tone 数")
    axes[0].set_ylim(0, 72)
    axes[0].set_title("H 路径完整谱窗 tone 支持")
    axes[1].bar(gestures, [0 if v is None else v for v in win_n])
    axes[1].set_ylabel("完整窗个数（跨 tone 合计中位）")
    axes[1].set_title("H 路径完整窗计数")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("修正诊断 · 完整窗 STFT 覆盖（禁止把段内窗有效率当成全 tone 覆盖）")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_stft_coverage.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # sampling eligibility and reject reasons
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    elig = []
    reason_counts = Counter()
    for g in gestures:
        vals = []
        for it in processed:
            if it["trial"]["gesture"] != g:
                continue
            n_ok = it["features"]["H"]["n_seg_eligible"]
            n_all = max(it["features"]["H"]["n_seg_total"], 1)
            vals.append(n_ok / n_all)
            for row in it["features"]["H"]["sampling_rows"]:
                reason_counts[row["reason"] or "eligible"] += 1
        elig.append(nanmedian(vals))
    axes[0].bar(gestures, [0 if v is None else v for v in elig])
    axes[0].set_ylabel("合格连续段比例")
    axes[0].set_title("同 tone 连续段资格（H）")
    axes[0].tick_params(axis="x", rotation=20)
    labels = list(reason_counts.keys())
    axes[1].barh(labels, [reason_counts[k] for k in labels])
    axes[1].set_xlabel("H 路径连续段计数")
    axes[1].set_title("不合格原因")
    fig.suptitle("修正诊断 · 模拟 20 Hz 资格与失效原因（非实测 20 Hz）")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_sampling_eligibility.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # same-condition sampling amp std
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    native, aa, direct = [], [], []
    for g in gestures:
        ns, aa_s, d_s = [], [], []
        for it in processed:
            if it["trial"]["gesture"] != g:
                continue
            for row in it["features"]["H"]["sampling_rows"]:
                if not row.get("eligible"):
                    continue
                if row["native"]["amp_std"] is not None:
                    ns.append(row["native"]["amp_std"])
                if row["antialias"]["amp_std"] is not None:
                    aa_s.append(row["antialias"]["amp_std"])
                if row["direct"]["amp_std"] is not None:
                    d_s.append(row["direct"]["amp_std"])
        native.append(nanmedian(ns))
        aa.append(nanmedian(aa_s))
        direct.append(nanmedian(d_s))
    x = np.arange(len(gestures))
    ax.plot(x, native, marker="o", label="原生")
    ax.plot(x, aa, marker="s", label="抗混叠 20 Hz")
    ax.plot(x, direct, marker="^", label="直接抽取 20 Hz")
    ax.set_xticks(x)
    ax.set_xticklabels(gestures, rotation=20)
    ax.set_ylabel("幅值标准差（合格段中位）")
    ax.set_title("修正诊断 · 同 tone 同连续段采样对照（模拟，非实测 20 Hz）")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_sampling_paired.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    # origin schematic
    paths.extend(plot_origin_schematic(index, processed, fig_dir))
    paths.extend(plot_core_gallery(index, processed, fig_dir))
    paths.append(plot_phase_coverage(processed, gestures, fig_dir))
    paths.append(plot_static_suppression(processed, gestures, fig_dir))
    paths.append(plot_energy_heatmap(processed, fig_dir))
    return paths


def plot_phase_coverage(processed, gestures, fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    old, new = [], []
    for g in gestures:
        old.append(nanmedian([it["features"]["H"]["phase_coverage_old_def"] for it in processed if it["trial"]["gesture"] == g]))
        new.append(nanmedian([it["features"]["H"]["phase_duration_frac_median"] for it in processed if it["trial"]["gesture"] == g]))
    x = np.arange(len(gestures))
    ax.bar(x - 0.18, [0 if v is None else v for v in old], 0.36, label="合格 tone 数 / 72")
    ax.bar(x + 0.18, [0 if v is None else v for v in new], 0.36, label="最长合格段时长 / 核心时长")
    ax.set_xticks(x)
    ax.set_xticklabels(gestures, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_title("修正诊断 · 相位覆盖两种分母（H）")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_phase_coverage.png"
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def plot_static_suppression(processed, gestures, fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    for name, marker in (("H", "o"), ("M", "s"), ("Z_file", "^"), ("D", "d")):
        ys = []
        for g in gestures:
            vals = []
            for it in processed:
                if it["trial"]["gesture"] != g:
                    continue
                segs = it["features"][name]["amp_seg_tone_median"]
                finite = [v for v in segs if v is not None]
                vals.append(float(np.mean(finite)) if finite else None)
            ys.append(nanmedian([v for v in vals if v is not None]))
        ax.plot(gestures, ys, marker=marker, label=name)
    ax.set_ylabel("四段幅值均值的 tone 中位再平均")
    ax.set_title("修正诊断 · 静态抑制路径幅值尺度")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_static_suppression.png"
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def plot_energy_heatmap(processed, fig_dir: Path) -> str:
    # one heatmap: gesture x tone of median rP on H own mask
    gestures = []
    for it in processed:
        g = it["trial"]["gesture"]
        if g not in gestures:
            gestures.append(g)
    mat = np.full((len(gestures), len(TONES)), np.nan)
    for i, g in enumerate(gestures):
        stack = []
        for it in processed:
            if it["trial"]["gesture"] != g:
                continue
            stack.append(it["origins"]["H"]["own"]["rP_tone"][TONES])
        if stack:
            mat[i] = np.nanmedian(np.vstack(stack), axis=0)
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(gestures)))
    ax.set_yticklabels(gestures)
    ax.set_xlabel("可用频点序号（已去掉 21–23）")
    ax.set_title("修正诊断 · H 原点角向占比 r_P（自身能量掩码，5 次中位）")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_tone_rP_heatmap.png"
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def _rep_item(processed, gesture):
    rows = [it for it in processed if it["trial"]["gesture"] == gesture]
    rows = sorted(rows, key=lambda it: it["trial"]["repeat_index"])
    return rows[len(rows) // 2]


def plot_origin_schematic(index, processed, fig_dir: Path) -> list[str]:
    paths = []
    gestures = []
    for it in processed:
        if it["trial"]["gesture"] not in gestures:
            gestures.append(it["trial"]["gesture"])
    fig, axes = plt.subplots(len(gestures), 2, figsize=(9.6, 2.4 * len(gestures)))
    axes = np.atleast_2d(axes)
    file_map = {f["file_spec"]["file"]: f for f in index["files"]}
    for i, g in enumerate(gestures):
        item = _rep_item(processed, g)
        trial = item["trial"]
        audited = file_map[trial["file"]]
        h = audited["raw"]["h"]
        t = audited["raw"]["t_dev_ms"]
        pairs = item["pairs"]
        # choose tone: all three origins available, max common energy pairs, then smaller tone
        best = None
        for k in TONES:
            ok = True
            n_common = None
            for origin in ("H", "M", "Z_file"):
                pack = item["origins"].get(origin) or {}
                if not pack.get("available"):
                    ok = False
                    break
                n = int(pack["dec"]["energy_ok"][k].sum())
                n_common = n if n_common is None else min(n_common, n)
            if not ok or not n_common:
                continue
            key = (n_common, -int(k))
            if best is None or key > best[0]:
                best = (key, int(k), n_common)
        ax0, ax1 = axes[i, 0], axes[i, 1]
        if best is None:
            ax0.set_title(f"{g} · 无共同有效 tone")
            ax1.set_axis_off()
            continue
        k = best[1]
        win = pairs["win_idx"]
        ax0.plot(h[k, win].real, h[k, win].imag, "-", lw=0.8, color="C0", label="H")
        centers = {
            "O": 0 + 0j,
            "M": item["m_ref"]["center"][k],
            "Z_file": item["origins"]["Z_file"]["center"][k] if item["origins"]["Z_file"].get("available") else np.nan,
        }
        ax0.scatter([0], [0], c="k", s=18, label="O")
        if np.isfinite(centers["M"].real):
            ax0.scatter([centers["M"].real], [centers["M"].imag], c="C1", s=18, label="μ_trial")
        if np.isfinite(np.real(centers["Z_file"])):
            ax0.scatter([np.real(centers["Z_file"])], [np.imag(centers["Z_file"])], c="C2", s=18, label="b_file")
        ax0.set_aspect("equal", adjustable="datalim")
        ax0.set_title(f"{g} · {trial['trial_id']} · tone {k}")
        ax0.legend(fontsize=7)
        for origin, color in (("H", "C0"), ("M", "C1"), ("Z_file", "C2")):
            x, v = item["series"][origin]
            ax1.plot(np.where(v[k, win], x[k, win].real, np.nan), np.where(v[k, win], x[k, win].imag, np.nan), lw=0.8, color=color, label=origin)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_title("平移后轨迹")
        ax1.legend(fontsize=7)
        txt = (
            f"O=(0,0); M=({centers['M'].real:.2f},{centers['M'].imag:.2f}); "
            f"Z_file=({np.real(centers['Z_file']):.2f},{np.imag(centers['Z_file']):.2f})"
        )
        ax0.set_xlabel(txt)
    fig.suptitle("修正诊断 · 原始 I/Q 坐标原点示意（同一 trial/tone，禁止分路径另选频点）", y=1.01)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_origin_schematic.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))
    return paths


def longest_fixed_span(valid: np.ndarray, win_idx: np.ndarray, min_tones: int = 3) -> tuple[np.ndarray, np.ndarray]:
    best = (0, 0)
    best_ap = np.zeros(N_GRID, dtype=bool)
    n = win_idx.size
    for i in range(n):
        ap = np.zeros(N_GRID, dtype=bool)
        ap[TONES] = True
        for j in range(i, n):
            ap &= valid[:, win_idx[j]]
            if int(ap[TONES].sum()) < min_tones:
                break
            if j - i + 1 > best[1] - best[0]:
                best = (i, j + 1)
                best_ap = ap.copy()
    if best[1] <= best[0]:
        return np.array([], dtype=int), best_ap
    return win_idx[best[0] : best[1]], best_ap


def plot_core_gallery(index, processed, fig_dir: Path) -> list[str]:
    paths = []
    gestures = []
    for it in processed:
        if it["trial"]["gesture"] not in gestures:
            gestures.append(it["trial"]["gesture"])
    file_map = {f["file_spec"]["file"]: f for f in index["files"]}

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.6))
    axes = axes.ravel()
    for ax, g in zip(axes, gestures):
        item = _rep_item(processed, g)
        trial = item["trial"]
        audited = file_map[trial["file"]]
        win = item["pairs"]["win_idx"]
        aperture = fixed_aperture_for_window(audited["raw"]["valid"], win)
        ax.set_axis_off()
        ax.set_title(
            f"{g}\n整段固定孔径 {int(aperture[TONES].sum())} tone\n"
            f"{'可画整段' if int(aperture[TONES].sum()) >= 3 else '整段孔径不足，不拼接局部片段'}"
        )
    for ax in axes[len(gestures) :]:
        ax.set_axis_off()
    fig.suptitle("修正诊断 · 无扩窗整段距离–多普勒资格（整段一致孔径）", y=1.02)
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_gallery_range_doppler_core.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    span3, ap3, span12, ok05 = [], [], [], []
    labels = []
    for g in gestures:
        item = _rep_item(processed, g)
        raw = file_map[item["trial"]["file"]]["raw"]
        span_a, ap_a = longest_fixed_span(raw["valid"], item["pairs"]["win_idx"], 3)
        span_b, ap_b = longest_fixed_span(raw["valid"], item["pairs"]["win_idx"], 12)
        labels.append(g)
        span3.append(int(span_a.size))
        ap3.append(int(ap_a[TONES].sum()) if span_a.size else 0)
        span12.append(int(span_b.size))
        nper = int(round(0.5 * 1000.0 / item["session_median_dt_ms"]))
        ok05.append(int(span_a.size >= nper))
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, span3, 0.36, label="孔径≥3 的最长片段帧数")
    axes[0].bar(x + 0.18, span12, 0.36, label="孔径≥12 的最长片段帧数")
    axes[0].axhline(17, color="k", ls="--", lw=0.8, label="0.5 s 主窗约 17 帧")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20)
    axes[0].set_ylabel("帧数")
    axes[0].set_title("代表重复的最长固定孔径片段")
    axes[0].legend(fontsize=8)
    axes[1].bar(labels, ap3)
    axes[1].set_ylabel("孔径≥3 时的实际 tone 数")
    axes[1].set_title("最长片段孔径（多为 3 tone，不作距离解释）")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle("修正诊断 · 核心段固定孔径可用性（整段孔径为 0，局部片段不冒充整段）")
    fig.tight_layout()
    p = fig_dir / f"{PREFIX}_gallery_aperture_availability.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))
    return paths


def before_after_rows(processed, old_amp_rows, old_feat_rows) -> list[dict]:
    old_amp = {(r.get("trial_id"), r.get("origin")): r for r in old_amp_rows}
    old_feat = {(r.get("trial_id"), r.get("rep")): r for r in old_feat_rows}
    rows = []
    for it in processed:
        tid = it["trial"]["trial_id"]
        for origin in ("H", "M", "Z_file"):
            new = it["origins"].get(origin) or {}
            old = old_amp.get((tid, origin), {})
            if not new.get("available"):
                continue
            for key_new, key_old in (
                ("rA_uniform", "rA_uniform"),
                ("rP_uniform", "rP_uniform"),
                ("mean_ET_per_pair", "mean_ET_per_pair"),
                ("signed_uniform", "signed_uniform"),
            ):
                nv = new["own"].get(key_new)
                ov = old.get(key_old)
                try:
                    ov_f = float(ov) if ov not in (None, "") else None
                except ValueError:
                    ov_f = None
                rows.append(
                    {
                        "trial_id": tid,
                        "gesture": it["trial"]["gesture"],
                        "family": "amp_phase",
                        "origin_or_rep": origin,
                        "metric": key_new,
                        "old": ov_f,
                        "new": nv,
                        "delta": (None if nv is None or ov_f is None else nv - ov_f),
                        "reason": "strict_window_pairs_and_reference",
                    }
                )
        for rep in FEATURE_REPS:
            old = old_feat.get((tid, rep), {})
            new = it["features"][rep]
            for key_new, key_old in (
                ("signed_uniform", "signed_uniform"),
                ("phase_coverage_old_def", "phase_coverage"),
                ("stft_signed_balance", "stft_tone_signed_balance"),
            ):
                nv = new.get(key_new)
                ov = old.get(key_old)
                try:
                    ov_f = float(ov) if ov not in (None, "") else None
                except ValueError:
                    ov_f = None
                rows.append(
                    {
                        "trial_id": tid,
                        "gesture": it["trial"]["gesture"],
                        "family": "low_rate",
                        "origin_or_rep": rep,
                        "metric": key_new,
                        "old": ov_f,
                        "new": nv,
                        "delta": (None if nv is None or ov_f is None else nv - ov_f),
                        "reason": "strict_pairs_full_window_stft_same_tone_sampling",
                    }
                )
    return rows


def main() -> None:
    setup_style()
    ipt.self_check_range_axis()
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    fig_dir = Path(dirs["figures_dir"])
    report_dir = Path(dirs["reports_dir"])
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    locked = lock_artifacts(old_artifact_paths(ROOT))
    checks = run_self_checks()
    print("self_checks", checks["pass"], "failed", checks["failed"])
    if not checks["pass"]:
        raise RuntimeError(f"self-checks failed: {checks['failed']}")

    index = build_batch_index(config_path, ROOT)
    events_csv = write_events_csv(index, report_dir / f"{PREFIX}_events.csv")
    print("events", index["summary"])

    processed = []
    origin_rows = []
    trial_rows = []
    phase_rows = []
    stft_rows = []
    sampling_rows = []
    pair_store = {
        "trial_id": [],
        "tone": [],
        "i0": [],
        "i1": [],
        "t_mid_ms": [],
        "dt_ms": [],
        "reason": [],
        "origin": [],
        "ET": [],
        "EA": [],
        "EP": [],
        "energy_ok": [],
        "dir_ok": [],
    }
    file_notes = []
    for audited in index["files"]:
        med = audited["interval"]["dt_median_ms"]
        centers = centers_for_file(audited, med)
        sat = scan_saturation(audited["raw"]["h"], audited["raw"]["valid"])
        file_notes.append(
            {
                "file": audited["file_spec"]["file"],
                "gesture": audited["file_spec"]["gesture"],
                "interval": audited["interval"],
                "n_reset_frames": audited["n_reset_frames"],
                "saturation": sat,
                "anomalies": audited["anomalies"],
                "z_file_role": audited.get("z_file_role"),
                "frame_type": audited["raw"]["frame_type"],
            }
        )
        for trial in audited["trials"]:
            item = process_trial(audited, trial, centers, med)
            processed.append(item)
            print(trial["trial_id"], trial["gesture"], "pairs", item["pairs"]["n_time_pairs"], "bound", item["bound_ok"])
            trial_rows.append(
                {
                    "trial_id": trial["trial_id"],
                    "file": trial["file"],
                    "gesture": trial["gesture"],
                    "task": trial["task"],
                    "repeat_index": trial["repeat_index"],
                    "duration_s": trial["duration_s"],
                    "n_frames": item["pairs"]["n_frames"],
                    "n_time_pairs": item["pairs"]["n_time_pairs"],
                    "n_tone_pairs": item["pairs"]["n_tone_pairs"],
                    "bound_ok": item["bound_ok"],
                    "session_median_dt_ms": med,
                    "trial_median_dt_ms": item["trial_median_dt_ms"],
                    "ref_gap_s": item["ref_gap_s"],
                    "aperture_n": item["aperture_n"],
                    "identity_pass": item["identity_pass"],
                    "H_rA": item["origins"]["H"]["own"]["rA_uniform"],
                    "H_signed": item["origins"]["H"]["own"]["signed_uniform"],
                    "H_mean_ET": item["origins"]["H"]["own"]["mean_ET_per_pair"],
                    "common_H_signed": (item.get("common") or {}).get("H", {}).get("signed_uniform"),
                    "stft_H_coverage": item["features"]["H"]["stft_window_coverage"],
                    "stft_H_balance": item["features"]["H"]["stft_signed_balance"],
                    "phase_H_coverage": item["features"]["H"]["phase_coverage_old_def"],
                    "phase_H_duration_frac": item["features"]["H"]["phase_duration_frac_median"],
                    "sampling_H_eligible_frac": item["features"]["H"]["n_seg_eligible"] / max(item["features"]["H"]["n_seg_total"], 1),
                    "lobe_stft_available": item["lobe_stft"].get("available"),
                    "lobe_stft_reason": item["lobe_stft"].get("reason"),
                    "lobe_stft_n_valid": item["lobe_stft"].get("n_valid"),
                    "lobe_stft_n_candidate": item["lobe_stft"].get("n_candidate"),
                    "trial_aperture_n": item["aperture_n"],
                    "stft_H_tone_ok": item["features"]["H"]["stft_tone_ok"],
                }
            )
            for origin, pack in item["origins"].items():
                row = {
                    "trial_id": trial["trial_id"],
                    "gesture": trial["gesture"],
                    "origin": origin,
                    "available": pack.get("available"),
                    "note": pack.get("note"),
                }
                if pack.get("available"):
                    row.update(compact_own(pack["own"]))
                    row["identity_pass"] = pack["dec"]["identity"]["pass"]
                    if origin in (item.get("common") or {}):
                        row["common_rA"] = item["common"][origin]["rA_uniform"]
                        row["common_signed"] = item["common"][origin]["signed_uniform"]
                        row["common_mean_ET"] = item["common"][origin]["mean_ET_per_pair"]
                origin_rows.append(row)
            for name, feat in item["features"].items():
                phase_rows.append(
                    {
                        "trial_id": trial["trial_id"],
                        "gesture": trial["gesture"],
                        "rep": name,
                        "phase_tone_ok": feat["phase_tone_ok"],
                        "phase_coverage_old_def": feat["phase_coverage_old_def"],
                        "phase_duration_frac_median": feat["phase_duration_frac_median"],
                    }
                )
                stft_rows.append(
                    {
                        "trial_id": trial["trial_id"],
                        "gesture": trial["gesture"],
                        "rep": name,
                        "stft_tone_ok": feat["stft_tone_ok"],
                        "stft_valid_windows": feat["stft_valid_windows"],
                        "stft_candidate_windows": feat["stft_candidate_windows"],
                        "stft_window_coverage": feat["stft_window_coverage"],
                        "stft_signed_balance": feat["stft_signed_balance"],
                    }
                )
                for srow in feat["sampling_rows"]:
                    sampling_rows.append(
                        {
                            "trial_id": trial["trial_id"],
                            "gesture": trial["gesture"],
                            "rep": name,
                            "tone": srow["tone"],
                            "eligible": srow["eligible"],
                            "reason": srow["reason"],
                            "rate_hz": srow["rate_hz"],
                            "duration_s": srow["duration_s"],
                            "native_amp_std": (srow.get("native") or {}).get("amp_std"),
                            "antialias_amp_std": (srow.get("antialias") or {}).get("amp_std"),
                            "direct_amp_std": (srow.get("direct") or {}).get("amp_std"),
                            "native_signed": (srow.get("native") or {}).get("signed"),
                            "antialias_signed": (srow.get("antialias") or {}).get("signed"),
                            "direct_signed": (srow.get("direct") or {}).get("signed"),
                        }
                    )
            # store H pairs only to keep npz smaller; reasons for all tones would explode
            pairs = item["pairs"]
            dec = item["origins"]["H"]["dec"]
            for k in TONES:
                for j in range(pairs["i0"].size):
                    pair_store["trial_id"].append(trial["trial_id"])
                    pair_store["tone"].append(int(k))
                    pair_store["i0"].append(int(pairs["i0"][j]))
                    pair_store["i1"].append(int(pairs["i1"][j]))
                    pair_store["t_mid_ms"].append(float(pairs["t_mid_ms"][j]))
                    pair_store["dt_ms"].append(float(pairs["dt_ms"][j]))
                    pair_store["reason"].append(str(pairs["tone_reason"][k, j]))
                    pair_store["origin"].append("H")
                    pair_store["ET"].append(float(dec["ET"][k, j]) if np.isfinite(dec["ET"][k, j]) else np.nan)
                    pair_store["EA"].append(float(dec["EA"][k, j]) if np.isfinite(dec["EA"][k, j]) else np.nan)
                    pair_store["EP"].append(float(dec["EP"][k, j]) if np.isfinite(dec["EP"][k, j]) else np.nan)
                    pair_store["energy_ok"].append(bool(dec["energy_ok"][k, j]))
                    pair_store["dir_ok"].append(bool(dec["dir_ok"][k, j]))

    write_csv(report_dir / f"{PREFIX}_trials.csv", trial_rows, ["trial_id", "file", "gesture"])
    write_csv(report_dir / f"{PREFIX}_origins.csv", origin_rows, ["trial_id", "gesture", "origin"])
    write_csv(report_dir / f"{PREFIX}_phase_runs.csv", phase_rows, ["trial_id", "gesture", "rep"])
    write_csv(report_dir / f"{PREFIX}_stft_windows.csv", stft_rows, ["trial_id", "gesture", "rep"])
    write_csv(report_dir / f"{PREFIX}_sampling.csv", sampling_rows, ["trial_id", "gesture", "rep", "tone"])

    old_amp = load_csv(report_dir / "ipt_amp_phase_trials.csv")
    old_feat = load_csv(report_dir / "ipt_low_rate_gestures_features.csv")
    ba_rows = before_after_rows(processed, old_amp, old_feat)
    write_csv(report_dir / f"{PREFIX}_before_after.csv", ba_rows, ["trial_id", "gesture", "family", "metric"])

    np.savez_compressed(
        report_dir / f"{PREFIX}_pairs.npz",
        **{k: np.asarray(v) for k, v in pair_store.items()},
        field_note=np.array("H origin strict pairs; ET/EA/EP independent; reasons per tone-pair"),
    )
    # compact features npz
    feat_payload = {}
    for it in processed:
        tid = it["trial"]["trial_id"]
        for name, feat in it["features"].items():
            feat_payload[f"{tid}__{name}__amp_seg"] = np.asarray(
                [np.nan if v is None else v for v in feat["amp_seg_tone_median"]], dtype=float
            )
    np.savez_compressed(report_dir / f"{PREFIX}_features.npz", **feat_payload)

    fig_paths = plot_all(index, processed, fig_dir)

    # reload checks
    reload_trials = load_csv(report_dir / f"{PREFIX}_trials.csv")
    reload_ok = len(reload_trials) == len(processed)
    unchanged = artifacts_unchanged(locked)

    # gesture-level medians
    gestures = []
    for it in processed:
        if it["trial"]["gesture"] not in gestures:
            gestures.append(it["trial"]["gesture"])
    gesture_summary = []
    for g in gestures:
        rows = [it for it in processed if it["trial"]["gesture"] == g]
        gesture_summary.append(
            {
                "gesture": g,
                "n": len(rows),
                "duration_median": nanmedian([r["trial"]["duration_s"] for r in rows]),
                "H_signed_median": nanmedian([r["origins"]["H"]["own"]["signed_uniform"] for r in rows]),
                "H_rA_median": nanmedian([r["origins"]["H"]["own"]["rA_uniform"] for r in rows]),
                "H_mean_ET_median": nanmedian([r["origins"]["H"]["own"]["mean_ET_per_pair"] for r in rows]),
                "Z_file_signed_common_median": nanmedian(
                    [r["common"].get("Z_file", {}).get("signed_uniform") for r in rows if r.get("common")]
                ),
                "stft_H_coverage_median": nanmedian([r["features"]["H"]["stft_window_coverage"] for r in rows]),
                "stft_H_tone_ok_median": nanmedian([r["features"]["H"]["stft_tone_ok"] for r in rows]),
                "lobe_stft_available_n": int(sum(1 for r in rows if r["lobe_stft"].get("available"))),
                "stft_H_balance_median": nanmedian([r["features"]["H"]["stft_signed_balance"] for r in rows]),
                "sampling_H_eligible_median": nanmedian(
                    [r["features"]["H"]["n_seg_eligible"] / max(r["features"]["H"]["n_seg_total"], 1) for r in rows]
                ),
                "phase_H_duration_frac_median": nanmedian([r["features"]["H"]["phase_duration_frac_median"] for r in rows]),
            }
        )

    # signed opposite for push/pull
    push = next(s for s in gesture_summary if s["gesture"] == "推")
    pull = next(s for s in gesture_summary if s["gesture"] == "拉")
    push_pull = {
        "H_signed_push": push["H_signed_median"],
        "H_signed_pull": pull["H_signed_median"],
        "H_opposite": bool(
            push["H_signed_median"] is not None
            and pull["H_signed_median"] is not None
            and push["H_signed_median"] * pull["H_signed_median"] < 0
        ),
        "stft_push": push["stft_H_balance_median"],
        "stft_pull": pull["stft_H_balance_median"],
        "stft_opposite": bool(
            push["stft_H_balance_median"] is not None
            and pull["stft_H_balance_median"] is not None
            and push["stft_H_balance_median"] * pull["stft_H_balance_median"] < 0
        ),
    }

    results = {
        "plan": "docs/plans/ipt_diagnostic_correction_plan.md",
        "config": str(config_path),
        "command": "python notebooks/scripts/chFusion_ipt_diagnostic_correction.py --config config/scenarios/ipt_amp_phase_20261223.json",
        "old_artifacts": locked,
        "old_artifacts_unchanged": unchanged,
        "self_checks": {k: v for k, v in checks.items() if k != "required"},
        "sampling_params": sampling_params(),
        "index_summary": index["summary"],
        "file_notes": file_notes,
        "n_trials": len(processed),
        "identity_all_pass": all(it["identity_pass"] for it in processed),
        "bound_all_ok": all(it["bound_ok"] for it in processed),
        "reload_trials_ok": reload_ok,
        "gesture_summary": gesture_summary,
        "push_pull": push_pull,
        "blocked": {
            "per_trial_Z": "无独立确认的逐次静止",
            "classification": "同日一类一文件，无合法折",
            "physical_direction": "无设备坐标与 I/Q 符号标定",
            "measured_20hz": "本批仅为模拟降采样",
            "intra_frame_tone_time": "仅有帧时间，[待确认]",
            "saturation_range": "[待确认]",
        },
        "figures": fig_paths,
        "events_csv": str(events_csv),
        "notes": [
            "旧函数保留，修正入口使用严格定义。",
            "帧内扫频时间、I/Q 物理符号和设备坐标仍为 [待确认]。",
            "不得把正负号解释成靠近或远离。",
        ],
    }
    out_json = report_dir / f"{PREFIX}_results.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("wrote", out_json)
    print("old_unchanged", unchanged["pass"])
    print("push_pull", push_pull)
    if not unchanged["pass"]:
        raise RuntimeError(f"old artifacts changed: {unchanged}")


if __name__ == "__main__":
    main()
