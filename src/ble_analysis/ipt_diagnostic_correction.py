"""Strict IPT diagnostic corrections for batch ipt_20261223.

Old amp-phase / low-rate functions stay unchanged so historical scripts remain
reproducible. This module implements the corrected definitions: both pair
endpoints inside the core window, no cross-gap differencing, full-window STFT,
fixed range aperture, and same-tone same-segment 20 Hz pairing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from ble_analysis.ipt_amp_phase import (
    check_identity,
    complex_mean,
    decompose_pair,
    valid_tones,
)
from ble_analysis.ipt_batch import N_GRID, STRUCTURAL_GAP, slice_mask

TONES = valid_tones()
NEAR_HALF = 0.9 * np.pi
GAP_FACTOR = 1.5
N_PROGRESS = 20
N_SEG = 4
FS_OUT_HZ = 20.0
AA_ORDER = 4
AA_CUTOFF_HZ = 0.45 * FS_OUT_HZ  # 9 Hz, reused from the December 23 antialias branch
DIRECT_MATCH_FRAC = 0.75  # |t_src - t_target| <= 0.75 / 20 Hz
EDGE_TRIM_S = 0.15  # filtfilt edge discard after low-pass
# Minimum mapped length is derived from filtfilt pad and edge trim, not a free coverage knob.
STFT_WINDOWS_S = (("w0p5", 0.5), ("w1p0", 1.0))
STFT_HOP_S = 0.1
C_MPS = 299_792_458.0
DF_HZ = 1.0e6
NFFT_RANGE = 512


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lock_artifacts(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        path = Path(path)
        rows.append(
            {
                "path": str(path),
                "exists": path.is_file(),
                "sha256": sha256_file(path),
                "nbytes": int(path.stat().st_size) if path.is_file() else None,
            }
        )
    return rows


def artifacts_unchanged(before: list[dict[str, Any]]) -> dict[str, Any]:
    changed = []
    missing = []
    for row in before:
        path = Path(row["path"])
        if not row["exists"]:
            if path.is_file():
                changed.append({"path": row["path"], "reason": "appeared_after_lock"})
            continue
        if not path.is_file():
            missing.append(row["path"])
            continue
        now = sha256_file(path)
        if now != row["sha256"]:
            changed.append({"path": row["path"], "reason": "hash_changed", "before": row["sha256"], "after": now})
    return {"pass": not changed and not missing, "changed": changed, "missing": missing}


def expected_points(duration_ms: float, median_dt_ms: float) -> int:
    if median_dt_ms is None or median_dt_ms <= 0 or duration_ms <= 0:
        return 0
    return int(np.ceil(duration_ms / median_dt_ms))


def static_reference(
    h: np.ndarray,
    valid: np.ndarray,
    t_dev_ms: np.ndarray,
    start_ms: float,
    end_ms: float,
    median_dt_ms: float,
) -> dict[str, Any]:
    """Per-tone complex mean on a marked static interval. No double-halving."""
    mask = slice_mask(t_dev_ms, start_ms, end_ms)
    duration_ms = float(end_ms - start_ms)
    expected = expected_points(duration_ms, median_dt_ms)
    center = np.full(N_GRID, np.nan + 1j * np.nan, dtype=np.complex128)
    ok = np.zeros(N_GRID, dtype=bool)
    n_valid = np.zeros(N_GRID, dtype=int)
    half_first = np.full(N_GRID, np.nan + 1j * np.nan, dtype=np.complex128)
    half_second = np.full(N_GRID, np.nan + 1j * np.nan, dtype=np.complex128)
    idx = np.flatnonzero(mask)
    mid = start_ms + 0.5 * duration_ms
    for k in TONES:
        m = mask & valid[k] & np.isfinite(h[k].real) & np.isfinite(h[k].imag)
        n = int(m.sum())
        n_valid[k] = n
        if n >= 3 and expected > 0 and n >= 0.5 * expected:
            mu = complex_mean(h[k], m)
            if mu is not None:
                center[k] = mu
                ok[k] = True
        left = m & (t_dev_ms < mid)
        right = m & (t_dev_ms >= mid)
        if int(left.sum()) >= 1:
            half_first[k] = complex_mean(h[k], left)
        if int(right.sum()) >= 1:
            half_second[k] = complex_mean(h[k], right)
    return {
        "center": center,
        "ok": ok,
        "n_valid": n_valid,
        "expected": expected,
        "n_frames": int(mask.sum()),
        "duration_ms": duration_ms,
        "half_first": half_first,
        "half_second": half_second,
        "rule": "n>=3 and n>=0.5*ceil(duration/session_median_dt); full marked interval",
    }


def trial_mean_reference(
    h: np.ndarray,
    valid: np.ndarray,
    t_dev_ms: np.ndarray,
    start_ms: float,
    end_ms: float,
) -> dict[str, Any]:
    """Independent core-window complex mean. Empty tones stay missing."""
    mask = slice_mask(t_dev_ms, start_ms, end_ms)
    center = np.full(N_GRID, np.nan + 1j * np.nan, dtype=np.complex128)
    ok = np.zeros(N_GRID, dtype=bool)
    n_valid = np.zeros(N_GRID, dtype=int)
    for k in TONES:
        m = mask & valid[k] & np.isfinite(h[k].real) & np.isfinite(h[k].imag)
        n = int(m.sum())
        n_valid[k] = n
        if n == 0:
            continue
        mu = complex_mean(h[k], m)
        if mu is not None:
            center[k] = mu
            ok[k] = True
    return {"center": center, "ok": ok, "n_valid": n_valid, "n_frames": int(mask.sum())}


def origin_series(h: np.ndarray, valid: np.ndarray, center: np.ndarray | None, ok: np.ndarray | None):
    if center is None:
        return h.copy(), valid.copy()
    x = h - center[:, None]
    v = valid & np.isfinite(center.real)[:, None]
    if ok is not None:
        v = v & ok[:, None]
    x = x.copy()
    x[~v] = np.nan + 1j * np.nan
    return x, v


def trial_median_dt_ms(t_dev_ms: np.ndarray, start_ms: float, end_ms: float) -> float | None:
    mask = slice_mask(t_dev_ms, start_ms, end_ms)
    t = t_dev_ms[mask]
    if t.size < 2:
        return None
    dt = np.diff(t)
    pos = dt[dt > 0]
    if pos.size == 0:
        return None
    return float(np.median(pos))


def _pair_reason(
    t_dev_ms: np.ndarray,
    reset: np.ndarray,
    i0: int,
    i1: int,
    start_ms: float,
    end_ms: float,
    median_dt_ms: float,
    obs0: bool,
    obs1: bool,
) -> str | None:
    in0 = start_ms <= t_dev_ms[i0] < end_ms
    in1 = start_ms <= t_dev_ms[i1] < end_ms
    if not (in0 and in1):
        if in0 or in1:
            return "endpoint_outside_window"
        return "both_outside_window"
    dt = t_dev_ms[i1] - t_dev_ms[i0]
    if dt <= 0:
        return "nonpositive_dt"
    if reset[i0] or reset[i1]:
        return "reset"
    if dt > GAP_FACTOR * median_dt_ms:
        return "long_interval"
    if not (obs0 and obs1):
        return "missing_or_nonfinite"
    return None


def strict_pair_table(
    t_dev_ms: np.ndarray,
    valid: np.ndarray,
    h: np.ndarray,
    reset: np.ndarray,
    start_ms: float,
    end_ms: float,
    median_dt_ms: float,
) -> dict[str, Any]:
    """Adjacent original-frame pairs with both endpoints inside [start, end)."""
    n = t_dev_ms.size
    win = slice_mask(t_dev_ms, start_ms, end_ms)
    win_idx = np.flatnonzero(win)
    n_frames = int(win_idx.size)
    cand_i0 = []
    cand_i1 = []
    for a, b in zip(win_idx[:-1], win_idx[1:]):
        if b == a + 1:
            cand_i0.append(int(a))
            cand_i1.append(int(b))
    # also record adjacent original frames that straddle the window edge
    edge_i0 = []
    edge_i1 = []
    if n >= 2:
        for i in range(n - 1):
            in0 = bool(win[i])
            in1 = bool(win[i + 1])
            if in0 != in1:
                edge_i0.append(i)
                edge_i1.append(i + 1)

    cand_i0 = np.asarray(cand_i0, dtype=int)
    cand_i1 = np.asarray(cand_i1, dtype=int)
    n_cand = int(cand_i0.size)
    dt = t_dev_ms[cand_i1] - t_dev_ms[cand_i0] if n_cand else np.array([])
    t_mid = 0.5 * (t_dev_ms[cand_i0] + t_dev_ms[cand_i1]) if n_cand else np.array([])
    time_ok = np.zeros(n_cand, dtype=bool)
    time_reason = np.array(["none"] * n_cand, dtype=object)
    for j in range(n_cand):
        reason = _pair_reason(
            t_dev_ms, reset, int(cand_i0[j]), int(cand_i1[j]), start_ms, end_ms, median_dt_ms, True, True
        )
        if reason is None:
            time_ok[j] = True
            time_reason[j] = "ok"
        else:
            time_reason[j] = reason

    tone_ok = np.zeros((N_GRID, n_cand), dtype=bool)
    tone_reason = np.full((N_GRID, n_cand), "structural_or_unused", dtype=object)
    for k in TONES:
        for j in range(n_cand):
            i0 = int(cand_i0[j])
            i1 = int(cand_i1[j])
            obs0 = bool(valid[k, i0] and np.isfinite(h[k, i0].real) and np.isfinite(h[k, i0].imag))
            obs1 = bool(valid[k, i1] and np.isfinite(h[k, i1].real) and np.isfinite(h[k, i1].imag))
            reason = _pair_reason(t_dev_ms, reset, i0, i1, start_ms, end_ms, median_dt_ms, obs0, obs1)
            if reason is None:
                tone_ok[k, j] = True
                tone_reason[k, j] = "ok"
            else:
                tone_reason[k, j] = reason

    n_time_pairs = int(np.sum(time_ok))
    n_tone_pairs = int(tone_ok[TONES].sum())
    max_pairs = max(n_frames - 1, 0)
    return {
        "win_idx": win_idx,
        "n_frames": n_frames,
        "i0": cand_i0,
        "i1": cand_i1,
        "dt_ms": dt,
        "t_mid_ms": t_mid,
        "time_ok": time_ok,
        "time_reason": time_reason,
        "tone_ok": tone_ok,
        "tone_reason": tone_reason,
        "edge_i0": np.asarray(edge_i0, dtype=int),
        "edge_i1": np.asarray(edge_i1, dtype=int),
        "n_time_pairs": n_time_pairs,
        "n_tone_pairs": n_tone_pairs,
        "max_pairs_bound": max_pairs,
        "bound_ok": bool(n_time_pairs <= max_pairs and all(int(tone_ok[k].sum()) <= max_pairs for k in TONES)),
        "median_dt_ms": float(median_dt_ms),
        "gap_limit_ms": float(GAP_FACTOR * median_dt_ms),
    }


def first_difference_from_pairs(h: np.ndarray, pairs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference only accepted original-frame pairs. First window frame stays missing."""
    n = h.shape[1]
    d = np.full_like(h, np.nan + 1j * np.nan)
    v = np.zeros(h.shape, dtype=bool)
    t_mid = np.full(n, np.nan)
    for j, (i0, i1) in enumerate(zip(pairs["i0"], pairs["i1"])):
        t_mid[int(i1)] = float(pairs["t_mid_ms"][j])
        for k in TONES:
            if pairs["tone_ok"][k, j]:
                d[k, int(i1)] = h[k, int(i1)] - h[k, int(i0)]
                v[k, int(i1)] = True
    return d, v, t_mid


def d_rotation_pairs(pairs: dict[str, Any], d_valid: np.ndarray) -> np.ndarray:
    """D rotation uses two valid differences that share the middle original frame."""
    n_cand = int(pairs["i0"].size)
    ok = np.zeros((N_GRID, max(n_cand - 1, 0)), dtype=bool)
    if n_cand < 2:
        return ok
    for j in range(n_cand - 1):
        i_mid_a = int(pairs["i1"][j])
        i_mid_b = int(pairs["i0"][j + 1])
        if i_mid_a != i_mid_b:
            continue
        if not (pairs["time_ok"][j] and pairs["time_ok"][j + 1]):
            continue
        for k in TONES:
            if pairs["tone_ok"][k, j] and pairs["tone_ok"][k, j + 1] and d_valid[k, i_mid_a] and d_valid[k, int(pairs["i1"][j + 1])]:
                ok[k, j] = True
    return ok


def decompose_origin_pairs(
    x: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    valid: np.ndarray,
    pairs: dict[str, Any],
) -> dict[str, Any]:
    n_cand = int(pairs["i0"].size)
    et = np.full((N_GRID, n_cand), np.nan)
    ea = np.full((N_GRID, n_cand), np.nan)
    ep = np.full((N_GRID, n_cand), np.nan)
    delta = np.full((N_GRID, n_cand), np.nan)
    q = np.full((N_GRID, n_cand), np.nan + 1j * np.nan)
    energy_ok = np.zeros((N_GRID, n_cand), dtype=bool)
    dir_ok = np.zeros((N_GRID, n_cand), dtype=bool)
    xx = np.full((N_GRID, n_cand), np.nan + 1j * np.nan)
    yy = np.full((N_GRID, n_cand), np.nan + 1j * np.nan)
    hx = np.full((N_GRID, n_cand), np.nan + 1j * np.nan)
    hy = np.full((N_GRID, n_cand), np.nan + 1j * np.nan)
    for j, (i0, i1) in enumerate(zip(pairs["i0"], pairs["i1"])):
        i0 = int(i0)
        i1 = int(i1)
        tone_ok = pairs["tone_ok"][:, j] & v[:, i0] & v[:, i1] & valid[:, i0] & valid[:, i1]
        if not np.any(tone_ok):
            continue
        dec = decompose_pair(x[tone_ok, i0], x[tone_ok, i1])
        et[tone_ok, j] = dec["ET"]
        ea[tone_ok, j] = dec["EA"]
        ep[tone_ok, j] = dec["EP"]
        delta[tone_ok, j] = dec["delta"]
        q[tone_ok, j] = dec["q"]
        energy_ok[tone_ok, j] = True
        good_dir = (dec["a"] > 0) & (dec["b"] > 0) & np.isfinite(dec["delta"]) & (np.abs(dec["delta"]) < NEAR_HALF)
        dir_ok[tone_ok, j] = good_dir
        xx[tone_ok, j] = x[tone_ok, i0]
        yy[tone_ok, j] = x[tone_ok, i1]
        hx[tone_ok, j] = h[tone_ok, i0]
        hy[tone_ok, j] = h[tone_ok, i1]
    identity = {"pass": True, "n_pairs": 0, "note": "no_valid_pairs"}
    finite = energy_ok
    if np.any(finite):
        chk = check_identity(
            {"ET": et[finite], "EA": ea[finite], "EP": ep[finite]},
            xx[finite],
            yy[finite],
            hx[finite],
            hy[finite],
        )
        h_et = np.abs(hy[finite] - hx[finite]) ** 2
        trans_res = np.abs(et[finite] - h_et)
        trans_tol = 64.0 * np.finfo(np.float64).eps * np.maximum.reduce(
            [np.abs(hx[finite]) ** 2, np.abs(hy[finite]) ** 2, np.abs(xx[finite]) ** 2, np.abs(yy[finite]) ** 2]
        )
        identity = {
            "pass": bool(chk["pass"] and np.all(trans_res <= trans_tol + 1e-18)),
            "max_abs_residual": chk["max_abs_residual"],
            "n_over_tol": chk["n_over_tol"],
            "n_neg_ea": chk["n_neg_ea"],
            "n_neg_ep": chk["n_neg_ep"],
            "n_pairs": chk["n"],
            "max_translation_residual": float(np.max(trans_res)) if trans_res.size else 0.0,
            "n_translation_over": int(np.sum(trans_res > trans_tol + 1e-18)),
        }
        ea_f = ea[finite]
        ep_f = ep[finite]
        tol_f = chk["tol"]
        ea_f[(ea_f < 0) & (np.abs(ea_f) <= tol_f)] = 0.0
        ep_f[(ep_f < 0) & (np.abs(ep_f) <= tol_f)] = 0.0
        ea[finite] = ea_f
        ep[finite] = ep_f
    return {
        "ET": et,
        "EA": ea,
        "EP": ep,
        "delta": delta,
        "q": q,
        "energy_ok": energy_ok,
        "dir_ok": dir_ok,
        "identity": identity,
        "x0": xx,
        "x1": yy,
    }


def _nanmean(x) -> float | None:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.mean(arr))


def summarize_energy_rotation(pack: dict[str, Any], energy_mask: np.ndarray, dir_mask: np.ndarray) -> dict[str, Any]:
    et, ea, ep, q = pack["ET"], pack["EA"], pack["EP"], pack["q"]
    r_a = np.full(N_GRID, np.nan)
    r_p = np.full(N_GRID, np.nan)
    signed = np.full(N_GRID, np.nan)
    unsigned = np.full(N_GRID, np.nan)
    unit = np.full(N_GRID, np.nan)
    n_e = np.zeros(N_GRID, dtype=int)
    n_d = np.zeros(N_GRID, dtype=int)
    et_s = np.zeros(N_GRID)
    ea_s = np.zeros(N_GRID)
    ep_s = np.zeros(N_GRID)
    zero_den = []
    for k in TONES:
        m = energy_mask[k]
        n_e[k] = int(m.sum())
        if n_e[k] == 0:
            continue
        et_s[k] = float(np.nansum(et[k, m]))
        ea_s[k] = float(np.nansum(ea[k, m]))
        ep_s[k] = float(np.nansum(ep[k, m]))
        if et_s[k] > 0:
            r_a[k] = ea_s[k] / et_s[k]
            r_p[k] = ep_s[k] / et_s[k]
        else:
            zero_den.append(int(k))
        d = dir_mask[k]
        n_d[k] = int(d.sum())
        if n_d[k] == 0:
            continue
        qq = q[k, d]
        den = float(np.sum(np.abs(qq)))
        if den <= 0:
            continue
        signed[k] = float(np.sum(np.imag(qq)) / den)
        unsigned[k] = float(np.sum(np.abs(np.imag(qq))) / den)
        unit[k] = float(np.mean(np.sin(np.angle(qq))))
    usable_r = np.isfinite(r_a)
    usable_s = np.isfinite(signed)
    pos = int(np.sum(usable_s & (signed > 0)))
    neg = int(np.sum(usable_s & (signed < 0)))
    zero = int(np.sum(usable_s & (signed == 0)))
    et_tot = float(np.sum(et_s[TONES]))
    ea_tot = float(np.sum(ea_s[TONES]))
    ep_tot = float(np.sum(ep_s[TONES]))
    n_pair_tone = int(np.sum(n_e[TONES]))
    return {
        "n_tone_energy": int(np.sum(n_e[TONES] > 0)),
        "n_pair_tone": n_pair_tone,
        "n_tone_dir": int(np.sum(usable_s)),
        "ET_sum": et_tot,
        "EA_sum": ea_tot,
        "EP_sum": ep_tot,
        "rA_uniform": _nanmean(r_a[TONES]),
        "rP_uniform": _nanmean(r_p[TONES]),
        "rA_energy": (ea_tot / et_tot) if et_tot > 0 else None,
        "rP_energy": (ep_tot / et_tot) if et_tot > 0 else None,
        "mean_ET_per_pair": (et_tot / n_pair_tone) if n_pair_tone else None,
        "mean_EA_per_pair": (ea_tot / n_pair_tone) if n_pair_tone else None,
        "mean_EP_per_pair": (ep_tot / n_pair_tone) if n_pair_tone else None,
        "signed_uniform": _nanmean(signed[TONES]),
        "unsigned_uniform": _nanmean(unsigned[TONES]),
        "unit_uniform": _nanmean(unit[TONES]),
        "n_tone_pos": pos,
        "n_tone_neg": neg,
        "n_tone_zero": zero,
        "zero_den_tones": zero_den,
        "rA_tone": r_a,
        "rP_tone": r_p,
        "signed_tone": signed,
        "n_energy_tone": n_e,
        "n_dir_tone": n_d,
    }


def continuous_segments(
    t_dev_ms: np.ndarray,
    valid_1d: np.ndarray,
    reset: np.ndarray,
    median_dt_ms: float,
    win_idx: np.ndarray,
) -> list[tuple[int, int]]:
    """Inclusive-exclusive index runs of consecutive original frames inside the window."""
    if win_idx.size == 0:
        return []
    segs = []
    start = None
    prev = None
    limit = GAP_FACTOR * median_dt_ms
    for i in win_idx:
        i = int(i)
        good = bool(valid_1d[i] and (not reset[i]))
        if not good:
            if start is not None:
                segs.append((start, prev + 1))
            start = None
            prev = None
            continue
        if start is None:
            start = i
            prev = i
            continue
        dt = t_dev_ms[i] - t_dev_ms[prev]
        consecutive = i == prev + 1
        if (not consecutive) or dt <= 0 or dt > limit or reset[prev]:
            segs.append((start, prev + 1))
            start = i
        prev = i
    if start is not None and prev is not None:
        segs.append((start, prev + 1))
    return segs


def map_segment_native(
    t_dev_ms: np.ndarray,
    y: np.ndarray,
    i0: int,
    i1: int,
    fs_native: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    t = t_dev_ms[i0:i1] / 1000.0
    z = y[i0:i1]
    if t.size < 2 or fs_native <= 0:
        return None
    dt = 1.0 / fs_native
    t_u = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    if t_u.size < 2:
        return None
    yr = np.interp(t_u, t, z.real) + 1j * np.interp(t_u, t, z.imag)
    return t_u, yr


def _band_masks(freq: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "dc": np.abs(freq) < 1e-9,
        "pos_0_4": (freq > 0.0) & (freq <= 4.0),
        "pos_4_8": (freq > 4.0) & (freq <= 8.0),
        "neg_0_4": (freq >= -4.0) & (freq < 0.0),
        "neg_4_8": (freq >= -8.0) & (freq < -4.0),
    }


def stft_full_windows(
    t_u: np.ndarray,
    y_u: np.ndarray,
    fs: float,
    win_s: float,
    hop_s: float,
) -> dict[str, Any]:
    nper = int(round(win_s * fs))
    hop = int(round(hop_s * fs))
    hop = max(hop, 1)
    out = {
        "nper": nper,
        "hop": hop,
        "win_s": win_s,
        "n_candidate": 0,
        "n_valid": 0,
        "windows": [],
        "reason": None,
    }
    if nper < 4 or y_u.size < nper:
        out["reason"] = "window_too_short_or_series_short"
        return out
    window = np.hanning(nper)
    win_norm = float(np.sum(window ** 2))
    starts = list(range(0, y_u.size - nper + 1, hop))
    out["n_candidate"] = len(starts)
    powers = []
    freqs = None
    for s in starts:
        sl = y_u[s : s + nper]
        t0 = float(t_u[s])
        t1 = float(t_u[s + nper - 1])
        rec = {"t_start_s": t0, "t_end_s": t1, "n": nper, "valid": False, "reason": None}
        if not np.all(np.isfinite(sl.real) & np.isfinite(sl.imag)):
            rec["reason"] = "incomplete_window"
            out["windows"].append(rec)
            continue
        spec = np.fft.fftshift(np.fft.fft(sl * window, n=nper))
        freq = np.fft.fftshift(np.fft.fftfreq(nper, d=1.0 / fs))
        power = (np.abs(spec) ** 2) / max(win_norm * fs, 1e-18)
        total = float(np.sum(power))
        rec["valid"] = True
        rec["total_power"] = total
        rec["power"] = power
        rec["freq"] = freq
        if total <= 0:
            rec["reason"] = "zero_energy"
        out["windows"].append(rec)
        out["n_valid"] += 1
        powers.append(power)
        freqs = freq
    if out["n_valid"] == 0:
        out["reason"] = out["reason"] or "no_full_window"
        return out
    p = np.stack(powers, axis=1)
    masks = _band_masks(freqs)
    pn = p / np.maximum(np.sum(p, axis=0, keepdims=True), 1e-18)
    summary = {}
    for name, mask in masks.items():
        band = np.sum(pn[mask], axis=0) if np.any(mask) else np.zeros(p.shape[1])
        summary[name] = _summarize_track(band)
    fold_lo = (np.sum(pn[masks["pos_0_4"]], axis=0) if np.any(masks["pos_0_4"]) else 0) + (
        np.sum(pn[masks["neg_0_4"]], axis=0) if np.any(masks["neg_0_4"]) else 0
    )
    fold_hi = (np.sum(pn[masks["pos_4_8"]], axis=0) if np.any(masks["pos_4_8"]) else 0) + (
        np.sum(pn[masks["neg_4_8"]], axis=0) if np.any(masks["neg_4_8"]) else 0
    )
    summary["fold_0_4"] = _summarize_track(np.asarray(fold_lo, dtype=float))
    summary["fold_4_8"] = _summarize_track(np.asarray(fold_hi, dtype=float))
    pos = np.sum(pn[masks["pos_0_4"] | masks["pos_4_8"]], axis=0)
    neg = np.sum(pn[masks["neg_0_4"] | masks["neg_4_8"]], axis=0)
    summary["signed_balance"] = float(np.mean(pos - neg))
    summary["n_win"] = int(p.shape[1])
    summary["freq"] = freqs
    out["summary"] = summary
    out["reason"] = None
    return out


def _summarize_track(arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return {"mean": None, "max": None, "peak_frac": None, "n_win": 0}
    imax = int(np.argmax(arr))
    return {
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "peak_frac": float(imax / max(arr.size - 1, 1)) if arr.size > 1 else None,
        "n_win": int(arr.size),
    }


def tone_stft_features(
    t_dev_ms: np.ndarray,
    y: np.ndarray,
    valid_1d: np.ndarray,
    reset: np.ndarray,
    win_idx: np.ndarray,
    median_dt_ms: float,
) -> dict[str, Any]:
    fs = 1000.0 / median_dt_ms
    segs = continuous_segments(t_dev_ms, valid_1d, reset, median_dt_ms, win_idx)
    result = {"fs_native": fs, "n_segments": len(segs), "windows": {}, "n_valid_total": 0, "n_candidate_total": 0}
    for name, win_s in STFT_WINDOWS_S:
        merged = {
            "n_candidate": 0,
            "n_valid": 0,
            "nper": int(round(win_s * fs)),
            "hop": max(int(round(STFT_HOP_S * fs)), 1),
            "summaries": [],
            "reason": None,
        }
        for a, b in segs:
            mapped = map_segment_native(t_dev_ms, y, a, b, fs)
            if mapped is None:
                continue
            t_u, y_u = mapped
            st = stft_full_windows(t_u, y_u, fs, win_s, STFT_HOP_S)
            merged["n_candidate"] += st["n_candidate"]
            merged["n_valid"] += st["n_valid"]
            if st.get("summary"):
                merged["summaries"].append(st["summary"])
        if merged["n_valid"] == 0:
            merged["reason"] = "no_full_window"
            merged["summary"] = None
        else:
            keys = ["dc", "pos_0_4", "pos_4_8", "neg_0_4", "neg_4_8", "fold_0_4", "fold_4_8"]
            summary = {}
            for key in keys:
                means = [s[key]["mean"] for s in merged["summaries"] if s[key]["mean"] is not None]
                summary[key] = {"mean": float(np.mean(means)) if means else None, "n_seg": len(means)}
            bals = [s["signed_balance"] for s in merged["summaries"]]
            summary["signed_balance"] = float(np.mean(bals)) if bals else None
            summary["n_win"] = merged["n_valid"]
            merged["summary"] = summary
        result["windows"][name] = merged
        result["n_valid_total"] += merged["n_valid"]
        result["n_candidate_total"] += merged["n_candidate"]
    return result


def range_profiles_fixed(h_ft: np.ndarray, aperture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IFFT on a fixed tone aperture. Structural gaps and unused bins stay zero."""
    n_tone, n_slow = h_ft.shape
    window = np.hanning(n_tone)
    spec = np.zeros((NFFT_RANGE, n_slow), dtype=np.complex128)
    use = aperture.copy()
    for k in STRUCTURAL_GAP:
        if 0 <= k < n_tone:
            use[k] = False
    spec[:n_tone] = np.where(use[:, None], h_ft * window[:, None], 0.0)
    cir = np.fft.ifft(spec, axis=0)
    tau = np.fft.fftfreq(NFFT_RANGE, d=DF_HZ)
    rng = C_MPS * tau / 2.0
    return np.fft.fftshift(cir, axes=0), np.fft.fftshift(rng)


def fixed_aperture_for_window(valid: np.ndarray, win_idx: np.ndarray) -> np.ndarray:
    aperture = np.zeros(N_GRID, dtype=bool)
    if win_idx.size == 0:
        return aperture
    for k in TONES:
        aperture[k] = bool(np.all(valid[k, win_idx]))
    return aperture


def choose_main_lobe_fixed(h: np.ndarray, aperture: np.ndarray, win_idx: np.ndarray) -> int | None:
    if win_idx.size == 0 or int(np.sum(aperture[TONES])) < 3:
        return None
    mean_h = np.zeros(N_GRID, dtype=np.complex128)
    for k in TONES:
        if not aperture[k]:
            continue
        mean_h[k] = np.mean(h[k, win_idx])
    cir, _ = range_profiles_fixed(mean_h[:, None], aperture)
    return int(np.argmax(np.abs(cir[:, 0])))


def longest_phase_run(
    t_dev_ms: np.ndarray,
    x: np.ndarray,
    valid_1d: np.ndarray,
    reset: np.ndarray,
    median_dt_ms: float,
    win_idx: np.ndarray,
) -> dict[str, Any]:
    """Break on gaps / resets / near-half turns, then keep the longest run (>=3)."""
    n = win_idx.size
    empty = {
        "valid": False,
        "reason": "no_run_ge_3",
        "start": None,
        "end": None,
        "n": 0,
        "duration_s": None,
        "breaks": [],
    }
    if n < 3:
        return empty
    breaks = []
    flags = np.zeros(n, dtype=bool)
    for j, i in enumerate(win_idx):
        i = int(i)
        ok = bool(valid_1d[i] and np.isfinite(x[i].real) and np.abs(x[i]) > 0 and (not reset[i]))
        flags[j] = ok
        if not ok:
            reason = "reset" if reset[i] else ("zero_or_invalid" if valid_1d[i] else "missing")
            if np.abs(x[i]) == 0 and valid_1d[i]:
                reason = "zero_modulus"
            breaks.append({"index": i, "reason": reason})
    # pair-level breaks
    pair_break_after = np.zeros(n, dtype=bool)
    for j in range(n - 1):
        i0 = int(win_idx[j])
        i1 = int(win_idx[j + 1])
        if i1 != i0 + 1:
            pair_break_after[j] = True
            breaks.append({"index": i0, "reason": "nonadjacent_original_frame"})
            continue
        dt = t_dev_ms[i1] - t_dev_ms[i0]
        if dt <= 0:
            pair_break_after[j] = True
            breaks.append({"index": i0, "reason": "nonpositive_dt"})
            continue
        if dt > GAP_FACTOR * median_dt_ms:
            pair_break_after[j] = True
            breaks.append({"index": i0, "reason": "long_interval"})
            continue
        if flags[j] and flags[j + 1]:
            dlt = np.angle(x[i1] * np.conjugate(x[i0]))
            if abs(dlt) >= NEAR_HALF:
                pair_break_after[j] = True
                breaks.append({"index": i0, "reason": "near_half_turn"})
    runs = []
    start = None
    for j in range(n):
        if flags[j] and start is None:
            start = j
        end_here = (not flags[j]) or pair_break_after[j] or j == n - 1
        if start is not None and end_here:
            end = j if (not flags[j]) else j + 1
            if end - start >= 3:
                runs.append((start, end))
            start = None if (not flags[j] or pair_break_after[j]) else start
            if pair_break_after[j]:
                start = None
            if not flags[j]:
                start = None
    if not runs:
        empty["breaks"] = breaks
        return empty
    runs.sort(key=lambda ab: (-(ab[1] - ab[0]), ab[0]))
    a, b = runs[0]
    idx = win_idx[a:b]
    seg = x[idx]
    q = seg[1:] * np.conjugate(seg[:-1])
    dlt = np.angle(q)
    cum = np.concatenate([[0.0], np.cumsum(dlt)])
    unwrap = np.unwrap(np.angle(seg))
    unwrap = unwrap - unwrap[0]
    t = t_dev_ms[idx]
    duration_s = float((t[-1] - t[0]) / 1000.0)
    return {
        "valid": True,
        "reason": None,
        "start": int(idx[0]),
        "end": int(idx[-1]) + 1,
        "n": int(idx.size),
        "duration_s": duration_s,
        "cum_end": float(cum[-1]),
        "unwrap_end": float(unwrap[-1]),
        "cum_unwrap_max_abs": float(np.max(np.abs(cum - unwrap))),
        "n_breaks": len(breaks),
        "breaks": breaks,
        "n_candidate_runs": len(runs),
    }


def sampling_params() -> dict[str, Any]:
    nyq_native_example = 0.5 * (1000.0 / 30.0)
    return {
        "fs_out_hz": FS_OUT_HZ,
        "grid_step_ms": 1000.0 / FS_OUT_HZ,
        "anchor": "action_start",
        "antialias_filter": "butterworth_lowpass",
        "antialias_order": AA_ORDER,
        "antialias_cutoff_hz": AA_CUTOFF_HZ,
        "native_nyquist_note": nyq_native_example,
        "direct_match_tol_ms": DIRECT_MATCH_FRAC * (1000.0 / FS_OUT_HZ),
        "direct_unique": True,
        "edge_trim_s": EDGE_TRIM_S,
        "min_aa_samples": "filtfilt padlen+1 and 2*edge_trim+8, computed from native rate",
        "eligibility": "continuous valid rate > 20 Hz and mapped length meets filter/edge requirement",
        "source": "reused December 23 antialias settings; documented before rerun",
    }


def _direct_unique(t_src: np.ndarray, y_src: np.ndarray, t_tgt: np.ndarray, tol_s: float):
    y = np.full(t_tgt.size, np.nan + 1j * np.nan)
    err = np.full(t_tgt.size, np.nan)
    used = np.zeros(t_src.size, dtype=bool)
    last = -1
    n_reuse_blocked = 0
    n_miss = 0
    for i, t in enumerate(t_tgt):
        if t_src.size == 0:
            n_miss += 1
            continue
        order = np.argsort(np.abs(t_src - t))
        chosen = None
        for j in order:
            j = int(j)
            if abs(t_src[j] - t) > tol_s:
                break
            if used[j] or j <= last:
                n_reuse_blocked += 1
                continue
            chosen = j
            break
        if chosen is None:
            n_miss += 1
            continue
        used[chosen] = True
        last = chosen
        y[i] = y_src[chosen]
        err[i] = float(t_src[chosen] - t)
    return y, err, {"n_miss": n_miss, "n_reuse_blocked": n_reuse_blocked, "n_used": int(used.sum())}


def resample_segment_three_ways(
    t_dev_ms: np.ndarray,
    y: np.ndarray,
    i0: int,
    i1: int,
    start_ms: float,
    median_dt_ms: float,
) -> dict[str, Any]:
    t = t_dev_ms[i0:i1] / 1000.0
    z = y[i0:i1]
    duration = float(t[-1] - t[0]) if t.size >= 2 else 0.0
    rate = float((t.size - 1) / duration) if duration > 0 else 0.0
    out = {
        "eligible": False,
        "reason": None,
        "n_native": int(t.size),
        "duration_s": duration,
        "rate_hz": rate,
        "native": None,
        "antialias": None,
        "direct": None,
    }
    if t.size < 3 or rate <= FS_OUT_HZ:
        out["reason"] = "rate_not_above_20hz_or_too_short"
        return out
    fs_native = 1000.0 / median_dt_ms
    mapped = map_segment_native(t_dev_ms, y, i0, i1, fs_native)
    if mapped is None:
        out["reason"] = "native_map_failed"
        return out
    t_n, y_n = mapped
    nyq = 0.5 * fs_native
    cutoff = min(AA_CUTOFF_HZ, 0.9 * nyq)
    if cutoff <= 0 or cutoff >= nyq:
        out["reason"] = "invalid_cutoff"
        return out
    b, a = signal.butter(AA_ORDER, cutoff / nyq, btype="low")
    padlen = 3 * max(len(a), len(b))
    trim = int(round(EDGE_TRIM_S * fs_native))
    min_n = max(padlen + 1, 2 * trim + 8)
    out["min_aa_samples"] = int(min_n)
    if y_n.size < min_n:
        out["reason"] = "short_segment_refuse_filter"
        return out
    try:
        yf = signal.filtfilt(b, a, y_n.real) + 1j * signal.filtfilt(b, a, y_n.imag)
    except ValueError:
        out["reason"] = "filtfilt_failed"
        return out
    if yf.size <= 2 * trim + 4:
        out["reason"] = "edge_trim_too_short"
        return out
    t_f = t_n[trim : yf.size - trim]
    y_f = yf[trim : yf.size - trim]
    t_start = start_ms / 1000.0
    step = 1.0 / FS_OUT_HZ
    t_first = max(t_f[0], t[0])
    t_last = min(t_f[-1], t[-1])
    # anchor 50 ms grid at action start
    k0 = int(np.ceil((t_first - t_start) / step - 1e-12))
    t_tgt = t_start + step * np.arange(k0, int(np.floor((t_last - t_start) / step + 1e-12)) + 1)
    t_tgt = t_tgt[(t_tgt >= t_first - 1e-12) & (t_tgt <= t_last + 1e-12)]
    if t_tgt.size < 3:
        out["reason"] = "too_few_20hz_targets"
        return out
    y_aa = np.interp(t_tgt, t_f, y_f.real) + 1j * np.interp(t_tgt, t_f, y_f.imag)
    y_dir, err, meta = _direct_unique(t, z, t_tgt, DIRECT_MATCH_FRAC / FS_OUT_HZ)
    native_mask = (t >= t_first) & (t <= t_last)
    out.update(
        {
            "eligible": True,
            "reason": None,
            "cutoff_hz": float(cutoff),
            "n_target": int(t_tgt.size),
            "t_target": t_tgt,
            "native": {"t": t[native_mask], "y": z[native_mask]},
            "antialias": {"t": t_tgt, "y": y_aa},
            "direct": {"t": t_tgt, "y": y_dir, "time_error_s": err, **meta},
        }
    )
    return out


def series_features(t: np.ndarray, y: np.ndarray, start_ms: float, end_ms: float) -> dict[str, Any]:
    finite = np.isfinite(y.real) & np.isfinite(y.imag)
    amp = np.abs(y)
    out = {
        "n": int(np.sum(finite)),
        "amp_std": float(np.std(amp[finite])) if np.any(finite) else None,
        "amp_mean": float(np.mean(amp[finite])) if np.any(finite) else None,
        "progress20": [None] * N_PROGRESS,
        "four_seg": [None] * N_SEG,
        "signed": None,
        "unsigned": None,
    }
    if not np.any(finite):
        return out
    dur = end_ms - start_ms
    t_ms = t * 1000.0
    for i in range(N_PROGRESS):
        a = start_ms + dur * i / N_PROGRESS
        b = start_ms + dur * (i + 1) / N_PROGRESS
        m = finite & (t_ms >= a) & (t_ms < b)
        if np.any(m):
            out["progress20"][i] = float(np.mean(amp[m]))
    for i in range(N_SEG):
        a = start_ms + dur * i / N_SEG
        b = start_ms + dur * (i + 1) / N_SEG
        m = finite & (t_ms >= a) & (t_ms < b)
        if np.any(m):
            out["four_seg"][i] = float(np.mean(amp[m]))
    # rotation on consecutive finite samples of this series
    num_s = num_u = den = 0.0
    idx = np.flatnonzero(finite)
    for a, b in zip(idx[:-1], idx[1:]):
        q = y[b] * np.conjugate(y[a])
        mag = np.abs(q)
        if mag <= 0:
            continue
        dlt = np.angle(q)
        if abs(dlt) >= NEAR_HALF:
            continue
        num_s += float(np.imag(q))
        num_u += float(np.abs(np.imag(q)))
        den += float(mag)
    if den > 0:
        out["signed"] = num_s / den
        out["unsigned"] = num_u / den
    return out


def four_seg_progress(t_ms: np.ndarray, y: np.ndarray, start_ms: float, end_ms: float) -> dict[str, Any]:
    dur = end_ms - start_ms
    segs = []
    prog = []
    finite = np.isfinite(y)
    for i in range(N_SEG):
        a = start_ms + dur * i / N_SEG
        b = start_ms + dur * (i + 1) / N_SEG
        m = finite & (t_ms >= a) & (t_ms < b)
        segs.append({"mean": float(np.mean(y[m])) if np.any(m) else None, "n": int(m.sum())})
    for i in range(N_PROGRESS):
        a = start_ms + dur * i / N_PROGRESS
        b = start_ms + dur * (i + 1) / N_PROGRESS
        m = finite & (t_ms >= a) & (t_ms < b)
        prog.append({"mean": float(np.mean(y[m])) if np.any(m) else None, "n": int(m.sum())})
    return {"four_seg": segs, "progress20": prog}


def run_self_checks() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # wrap / zero / missing / reset / long gap on pair table
    t = np.array([0.0, 30.0, 60.0, 90.0, 200.0, 230.0, 260.0])
    h = np.zeros((N_GRID, t.size), dtype=np.complex128)
    valid = np.zeros((N_GRID, t.size), dtype=bool)
    reset = np.zeros(t.size, dtype=bool)
    k = 0
    h[k] = np.array([1 + 0j, 1j, -1 + 0j, -1j, 1 + 0j, 1 + 0j, 1j])
    valid[k] = True
    valid[k, 2] = False
    reset[5] = True
    pairs = strict_pair_table(t, valid, h, reset, 0.0, 261.0, 30.0)
    reasons = [str(pairs["tone_reason"][k, j]) for j in range(pairs["i0"].size)]
    checks["pair_missing"] = "missing_or_nonfinite" in reasons
    checks["pair_reset"] = "reset" in reasons
    checks["pair_long"] = "long_interval" in reasons
    # both endpoints required: window [15, 80) should drop pairs that straddle
    pairs_edge = strict_pair_table(t, valid, h, reset, 15.0, 80.0, 30.0)
    checks["both_endpoints_in_window"] = bool(np.all((t[pairs_edge["i0"]] >= 15.0) & (t[pairs_edge["i1"]] < 80.0))) if pairs_edge["i0"].size else True
    d, vd, _ = first_difference_from_pairs(h, pairs)
    checks["d_first_missing"] = bool(not vd[k, 0])
    checks["d_no_cross_gap"] = bool(not vd[k, 3])  # frame 2 missing, cannot difference 1->3

    # file reference does not double-halve: 10 frames, 6 valid -> expected 10, half=5, should pass
    t2 = np.arange(0, 300, 30, dtype=float)
    h2 = np.ones((N_GRID, t2.size), dtype=np.complex128) * (2 + 3j)
    v2 = np.zeros((N_GRID, t2.size), dtype=bool)
    v2[0, :6] = True
    ref = static_reference(h2, v2, t2, 0.0, 300.0, 30.0)
    checks["reference_half_expected"] = bool(ref["ok"][0] and ref["expected"] == 10)
    v2b = np.zeros_like(v2)
    v2b[0, :4] = True
    refb = static_reference(h2, v2b, t2, 0.0, 300.0, 30.0)
    checks["reference_below_half_rejected"] = bool(not refb["ok"][0])

    # trial mean independent
    tm = trial_mean_reference(h2, v2, t2, 0.0, 300.0)
    checks["trial_mean_uses_valid"] = bool(tm["ok"][0] and abs(tm["center"][0] - (2 + 3j)) < 1e-12)

    # phase: first near-half then longer suffix; tie takes earliest
    t3 = np.arange(0, 12) * 30.0
    phase = np.linspace(0, 0.4, 12)
    phase[3:] = phase[3:] + 0.95 * np.pi  # break on pair 2->3, suffix stays smooth
    x = np.exp(1j * phase)
    valid3 = np.ones(12, dtype=bool)
    reset3 = np.zeros(12, dtype=bool)
    win = np.arange(12)
    run = longest_phase_run(t3, x, valid3, reset3, 30.0, win)
    checks["phase_longer_suffix"] = bool(run["valid"] and run["start"] == 3 and run["n"] == 9)
    x2 = np.exp(1j * np.linspace(0, 0.3, 12))
    x2[6] = x2[5] * np.exp(1j * 0.95 * np.pi)
    run2 = longest_phase_run(t3, x2, valid3, reset3, 30.0, win)
    # prefix 0..5 n=6, suffix 6..11 n=6, tie -> earliest start 0
    checks["phase_tie_earliest"] = bool(run2["valid"] and run2["start"] == 0 and run2["n"] == 6)
    const = np.full(12, 2 + 3j)
    zc = const - (2 + 3j)
    runz = longest_phase_run(t3, zc, valid3, reset3, 30.0, win)
    checks["phase_constant_after_Z_invalid"] = bool(not runz["valid"])
    bias = const.copy()
    runb = longest_phase_run(t3, bias, valid3, reset3, 30.0, win)
    checks["phase_fixed_bias_valid"] = bool(runb["valid"] and abs(runb["cum_end"]) < 1e-9)

    # STFT: gap yields no cross-break window; signed sinusoid swap
    fs = 1000.0 / 30.0
    t_u = np.arange(0, 2.0, 1.0 / fs)
    y_pos = np.exp(1j * 2 * np.pi * 3.0 * t_u)
    y_neg = np.exp(-1j * 2 * np.pi * 3.0 * t_u)
    st_pos = stft_full_windows(t_u, y_pos, fs, 0.5, 0.1)
    st_neg = stft_full_windows(t_u, y_neg, fs, 0.5, 0.1)
    checks["stft_pos_balance"] = bool(st_pos.get("summary") and st_pos["summary"]["signed_balance"] > 0.2)
    checks["stft_neg_balance"] = bool(st_neg.get("summary") and st_neg["summary"]["signed_balance"] < -0.2)
    fold_pos = st_pos["summary"]["fold_0_4"]["mean"] if st_pos.get("summary") else None
    fold_neg = st_neg["summary"]["fold_0_4"]["mean"] if st_neg.get("summary") else None
    checks["stft_fold_invariant"] = bool(fold_pos is not None and fold_neg is not None and abs(fold_pos - fold_neg) < 0.15)
    y_gap = y_pos.copy()
    y_gap[20:30] = np.nan
    st_gap = stft_full_windows(t_u, y_gap, fs, 0.5, 0.1)
    # windows overlapping the gap must be invalid
    nper = int(round(0.5 * fs))
    hop = max(int(round(0.1 * fs)), 1)
    leaked = 0
    for rec in st_gap["windows"]:
        s = int(round(rec["t_start_s"] * fs))
        if s < 30 and s + nper > 20 and rec["valid"]:
            leaked += 1
    checks["stft_gap_no_full_window"] = leaked == 0
    st_empty = stft_full_windows(t_u[:3], y_pos[:3], fs, 0.5, 0.1)
    checks["stft_short_missing"] = bool(st_empty["n_valid"] == 0 and st_empty["reason"])

    # sampling checks
    t_s = np.arange(0, 1.2, 0.03)
    y_in = np.exp(1j * 2 * np.pi * 3.0 * t_s)
    y_out = np.exp(1j * 2 * np.pi * 12.0 * t_s)
    pack_in = resample_segment_three_ways(t_s * 1000.0, y_in, 0, t_s.size, 0.0, 30.0)
    pack_out = resample_segment_three_ways(t_s * 1000.0, y_out, 0, t_s.size, 0.0, 30.0)
    checks["sampling_inband_eligible"] = bool(pack_in["eligible"])
    if pack_in["eligible"] and pack_out["eligible"]:
        aa_out = np.abs(pack_out["antialias"]["y"])
        dir_out = np.abs(pack_out["direct"]["y"])
        # out-of-band 12 Hz should be attenuated by antialias relative to direct alias
        checks["sampling_antialias_suppresses_oob"] = bool(np.nanmean(aa_out) < 0.6 * np.nanmean(dir_out))
        ydir = pack_in["direct"]["y"]
        checks["sampling_direct_has_values"] = bool(np.sum(np.isfinite(ydir.real)) >= 3)
    else:
        checks["sampling_antialias_suppresses_oob"] = False
        checks["sampling_direct_has_values"] = False
    short = resample_segment_three_ways(t_s[:8] * 1000.0, y_in[:8], 0, 8, 0.0, 30.0)
    checks["sampling_short_rejected"] = bool(not short["eligible"])
    mid = resample_segment_three_ways(t_s[:20] * 1000.0, y_in[:20], 0, 20, 0.0, 30.0)
    checks["sampling_half_second_not_silently_unfiltered"] = bool(
        (not mid["eligible"]) or mid.get("cutoff_hz") is not None
    )
    # unique nearest: two targets closer to same source should not reuse
    t_src = np.array([0.00, 0.05, 0.10])
    y_src = np.array([1 + 0j, 2 + 0j, 3 + 0j])
    t_tgt = np.array([0.049, 0.051])
    y_u, _, meta = _direct_unique(t_src, y_src, t_tgt, 0.04)
    n_finite = int(np.sum(np.isfinite(y_u.real)))
    checks["sampling_direct_unique"] = bool(n_finite <= 2 and meta["n_used"] == n_finite and len(set(np.round(y_u.real[np.isfinite(y_u.real)], 5))) == n_finite)

    # identity unit cases reused
    from ble_analysis.ipt_amp_phase import run_unit_checks

    unit = run_unit_checks()
    checks["amp_phase_unit"] = bool(unit["pass"])

    required = [
        "pair_missing",
        "pair_reset",
        "pair_long",
        "both_endpoints_in_window",
        "d_first_missing",
        "d_no_cross_gap",
        "reference_half_expected",
        "reference_below_half_rejected",
        "trial_mean_uses_valid",
        "phase_longer_suffix",
        "phase_tie_earliest",
        "phase_constant_after_Z_invalid",
        "phase_fixed_bias_valid",
        "stft_pos_balance",
        "stft_neg_balance",
        "stft_fold_invariant",
        "stft_gap_no_full_window",
        "stft_short_missing",
        "sampling_inband_eligible",
        "sampling_antialias_suppresses_oob",
        "sampling_direct_has_values",
        "sampling_short_rejected",
        "sampling_half_second_not_silently_unfiltered",
        "sampling_direct_unique",
        "amp_phase_unit",
    ]
    failed = [name for name in required if not checks.get(name)]
    checks["required"] = required
    checks["failed"] = failed
    checks["pass"] = len(failed) == 0
    return checks
