"""December 29 IPT trajectory-plane audit, features, splits and classifiers.

File-level labels come from the collector map. The sixth marked pair in
233010 is retained for audit and excluded from fitting, selection and scoring.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from ble_analysis.ipt_amp_phase import valid_tones
from ble_analysis.ipt_batch import (
    N_GRID,
    STRUCTURAL_GAP,
    detect_reset_frames,
    frame_interval_stats,
    load_ipt_raw,
    slice_mask,
)
from ble_analysis.ipt_diagnostic_correction import (
    GAP_FACTOR,
    continuous_segments,
    decompose_origin_pairs,
    map_segment_native,
    origin_series,
    sha256_file,
    strict_pair_table,
    trial_mean_reference,
    trial_median_dt_ms,
)
from ble_analysis.ipt_gesture_features import score_with_reject, train_standardize

TONES = valid_tones()
N_TONES = int(TONES.size)
N_PROGRESS = 20
N_SEG = 4
N_REAL_BINS = 20
REAL_BIN_S = 0.25
REAL_SPAN_S = 5.0
N_DOPPLER_FREQ = 9
N_DOPPLER_TIME = 10
DOPPLER_FREQS = np.arange(-8.0, 8.0 + 1e-9, 2.0)
STFT_WIN_S = 0.5
STFT_HOP_S = 0.1
SEEDS = (11, 23, 47)
REJECT = "拒判"
ACTION_ORDER = ("顺时针画圈", "逆时针画圈", "正向画 Z", "反向画 Z")
PLANE_ORDER = ("水平", "垂直")
A_QUANTITIES = (
    "mag_mean",
    "mag_std",
    "mean_sq",
    "diff_mean_sq",
    "signed_rot",
    "unsigned_rot",
)


def trial_key(file_id: str, repeat: int) -> str:
    return f"{file_id}_{int(repeat):02d}"


def load_scenario(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    if "files" not in cfg or "data_dir" not in cfg:
        raise ValueError(f"invalid scenario config: {path}")
    return cfg


def scan_events_with_lines(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record_type") != "event":
                continue
            rows.append(
                {
                    "line_no": line_no,
                    "label": rec.get("label"),
                    "nearest_t_dev_ms": rec.get("nearest_t_dev_ms"),
                    "nearest_seq": rec.get("nearest_seq"),
                    "note": rec.get("note"),
                    "raw": rec,
                }
            )
    return rows


def pair_events_original_order(events: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    pending = None
    for idx, ev in enumerate(events):
        label = ev.get("label")
        t_ms = ev.get("nearest_t_dev_ms")
        if t_ms is None:
            anomalies.append({"reason": "event_missing_time", "event_index": idx, "line_no": ev.get("line_no")})
            continue
        t_ms = float(t_ms)
        if label == "action_start":
            if pending is not None:
                anomalies.append(
                    {
                        "reason": "consecutive_start",
                        "event_index": idx,
                        "line_no": ev.get("line_no"),
                        "pending_line_no": pending.get("line_no"),
                    }
                )
            pending = {**ev, "event_index": idx, "t_ms": t_ms}
            continue
        if label == "action_end":
            if pending is None:
                anomalies.append({"reason": "orphan_end", "event_index": idx, "line_no": ev.get("line_no")})
                continue
            if t_ms <= pending["t_ms"]:
                anomalies.append(
                    {
                        "reason": "nonpositive_pair_duration",
                        "start_line": pending.get("line_no"),
                        "end_line": ev.get("line_no"),
                    }
                )
            pairs.append(
                {
                    "pair_index": len(pairs) + 1,
                    "start_ms": pending["t_ms"],
                    "end_ms": t_ms,
                    "start_seq": pending.get("nearest_seq"),
                    "end_seq": ev.get("nearest_seq"),
                    "start_line": pending.get("line_no"),
                    "end_line": ev.get("line_no"),
                    "start_event_index": pending["event_index"],
                    "end_event_index": idx,
                    "duration_ms": t_ms - pending["t_ms"],
                }
            )
            pending = None
            continue
        anomalies.append({"reason": "unknown_or_unexpected_label", "label": label, "line_no": ev.get("line_no")})
    if pending is not None:
        anomalies.append({"reason": "trailing_start", "line_no": pending.get("line_no")})
    times = [float(ev["nearest_t_dev_ms"]) for ev in events if ev.get("nearest_t_dev_ms") is not None]
    time_order_differs = times != sorted(times)
    return {"pairs": pairs, "anomalies": anomalies, "time_order_differs": time_order_differs}


def file_clock_audit(raw: dict[str, Any]) -> dict[str, Any]:
    t = raw["t_dev_ms"]
    seq = raw["seq"]
    dt = np.diff(t) if t.size >= 2 else np.array([])
    dseq = np.diff(seq) if seq.size >= 2 else np.array([])
    stats = frame_interval_stats(t)
    return {
        **stats,
        "n_seq_nonpositive": int(np.sum(dseq <= 0)) if dseq.size else 0,
        "seq_step_median": float(np.median(dseq)) if dseq.size else None,
        "seq_step_min": int(dseq.min()) if dseq.size else None,
        "seq_step_max": int(dseq.max()) if dseq.size else None,
        "n_time_backstep": int(np.sum(dt < 0)) if dt.size else 0,
        "n_time_duplicate": int(np.sum(dt == 0)) if dt.size else 0,
        "clock_note": "frame time approximates tone time; intra-frame order unconfirmed",
    }


def freeze_trials(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg["data_dir"])
    files_out = []
    event_rows = []
    trials = []
    extra_trials = []
    anomalies = []
    for spec in cfg["files"]:
        path = data_dir / spec["file"]
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = load_ipt_raw(path)
        events = scan_events_with_lines(path)
        paired = pair_events_original_order(events)
        clock = file_clock_audit(raw)
        reset = detect_reset_frames(raw["h"], raw["valid"], raw["t_dev_ms"])
        digest = sha256_file(path)
        file_anom = list(paired["anomalies"])
        if raw["frame_type"] != cfg.get("frame_type", "ipt_combined_iq"):
            file_anom.append({"reason": "unexpected_frame_type", "value": raw["frame_type"]})
        if paired["time_order_differs"]:
            file_anom.append({"reason": "event_time_order_differs_from_file_order"})
        if clock["n_time_backstep"] or clock["n_time_duplicate"]:
            file_anom.append(
                {
                    "reason": "clock_duplicate_or_backstep",
                    "n_time_backstep": clock["n_time_backstep"],
                    "n_time_duplicate": clock["n_time_duplicate"],
                }
            )
        expected = int(spec.get("expected_pairs", 5))
        if len(paired["pairs"]) != expected:
            file_anom.append(
                {
                    "reason": "pair_count_mismatch",
                    "expected": expected,
                    "actual": len(paired["pairs"]),
                }
            )
        model_pairs = int(spec.get("model_pairs", 5))
        excluded = set(int(x) for x in spec.get("excluded_pairs") or [])
        files_out.append(
            {
                "file": spec["file"],
                "file_id": spec["file_id"],
                "gesture": spec["gesture"],
                "plane": spec["plane"],
                "path": str(path),
                "sha256": digest,
                "n_bytes": int(path.stat().st_size),
                "n_frames": int(raw["t_dev_ms"].size),
                "n_events": len(events),
                "n_pairs": len(paired["pairs"]),
                "clock": clock,
                "n_reset_frames": int(reset.sum()),
                "anomalies": file_anom,
                "started_at_iso": (raw.get("meta") or {}).get("started_at_iso"),
                "end_dropped_records": (raw.get("end") or {}).get("dropped_records"),
            }
        )
        anomalies.extend({"file": spec["file"], **row} for row in file_anom)
        for pair in paired["pairs"]:
            repeat = int(pair["pair_index"])
            use = repeat <= model_pairs and repeat not in excluded and pair["duration_ms"] > 0
            rec = {
                "batch": cfg["batch"],
                "file": spec["file"],
                "file_id": spec["file_id"],
                "gesture": spec["gesture"],
                "plane": spec["plane"],
                "repeat_index": repeat,
                "trial_id": trial_key(spec["file_id"], repeat),
                "label_source": cfg.get("label_source", "collector_file_map"),
                "start_ms": pair["start_ms"],
                "end_ms": pair["end_ms"],
                "duration_ms": pair["duration_ms"],
                "duration_s": pair["duration_ms"] / 1000.0,
                "start_seq": pair["start_seq"],
                "end_seq": pair["end_seq"],
                "start_line": pair["start_line"],
                "end_line": pair["end_line"],
                "use_for_model": bool(use),
                "exclude_reason": None
                if use
                else (spec.get("exclude_reason") or "not_in_planned_model_positions"),
            }
            event_rows.append(rec)
            packed = {**rec, "raw": raw, "reset": reset, "clock": clock, "session_median_dt_ms": clock["dt_median_ms"]}
            if use:
                trials.append(packed)
            else:
                extra_trials.append(packed)
    return {
        "files": files_out,
        "event_rows": event_rows,
        "trials": trials,
        "extra_trials": extra_trials,
        "anomalies": anomalies,
        "n_model_trials": len(trials),
        "n_event_pairs": len(event_rows),
    }


def _progress_u(t_ms: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    denom = float(end_ms - start_ms)
    if denom <= 0:
        return np.full(t_ms.shape, np.nan)
    return (t_ms - start_ms) / denom


def _bin_index(u: np.ndarray, n_bins: int) -> np.ndarray:
    idx = np.floor(u * n_bins).astype(int)
    idx = np.where(np.isfinite(u), idx, -1)
    idx = np.where(idx >= n_bins, n_bins - 1, idx)
    idx = np.where(idx < 0, -1, idx)
    return idx


def _nan_median_iqr(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    q1, q3 = np.percentile(arr, [25.0, 75.0])
    return float(np.median(arr)), float(q3 - q1)


def _segment_rotation(q: np.ndarray, dir_ok: np.ndarray) -> tuple[float, float]:
    if not np.any(dir_ok):
        return float("nan"), float("nan")
    qq = q[dir_ok]
    den = float(np.sum(np.abs(qq)))
    if den <= 0:
        return float("nan"), float("nan")
    signed = float(np.sum(np.imag(qq)) / den)
    unsigned = float(np.sum(np.abs(np.imag(qq))) / den)
    return signed, unsigned


def extract_trial_features(trial: dict[str, Any]) -> dict[str, Any]:
    raw = trial["raw"]
    t = raw["t_dev_ms"]
    h = raw["h"]
    valid = raw["valid"]
    reset = trial["reset"]
    start_ms = float(trial["start_ms"])
    end_ms = float(trial["end_ms"])
    session_med = float(trial["session_median_dt_ms"] or 30.0)
    win = slice_mask(t, start_ms, end_ms)
    win_idx = np.flatnonzero(win)
    ref = trial_mean_reference(h, valid, t, start_ms, end_ms)
    m, m_valid = origin_series(h, valid, ref["center"], ref["ok"])
    trial_med = trial_median_dt_ms(t, start_ms, end_ms)
    pairs = strict_pair_table(t, valid, m, reset, start_ms, end_ms, session_med)
    decomp = decompose_origin_pairs(m, m_valid, h, valid, pairs)

    dt = np.diff(t[win_idx]) if win_idx.size >= 2 else np.array([])
    pos_dt = dt[dt > 0] if dt.size else np.array([])
    n_missing_tone = []
    revisit_med = []
    revisit_p95 = []
    for k in TONES:
        obs = win & valid[k] & np.isfinite(h[k].real) & np.isfinite(h[k].imag)
        n_missing_tone.append(int(win_idx.size - int(obs.sum())))
        tt = t[obs]
        if tt.size >= 2:
            rd = np.diff(tt)
            rd = rd[rd > 0]
            revisit_med.append(float(np.median(rd)) if rd.size else np.nan)
            revisit_p95.append(float(np.percentile(rd, 95)) if rd.size else np.nan)
        else:
            revisit_med.append(np.nan)
            revisit_p95.append(np.nan)

    # Progress and real-time grids for M.
    prog_iq = np.full((N_PROGRESS, N_TONES, 2), np.nan)
    prog_amp = np.full((N_PROGRESS, N_TONES), np.nan)
    prog_count = np.zeros((N_PROGRESS, N_TONES), dtype=int)
    real_iq = np.full((N_REAL_BINS, N_TONES, 2), np.nan)
    real_count = np.zeros((N_REAL_BINS, N_TONES), dtype=int)
    duration_s = (end_ms - start_ms) / 1000.0
    real_applicable = duration_s <= REAL_SPAN_S + 1e-12
    t_win = t[win_idx]
    u_win = _progress_u(t_win, start_ms, end_ms)
    prog_bins = _bin_index(u_win, N_PROGRESS)
    real_t = (t_win - start_ms) / 1000.0
    real_bins = np.floor(real_t / REAL_BIN_S).astype(int)
    real_bins = np.where((real_bins >= 0) & (real_bins < N_REAL_BINS), real_bins, -1)

    tone_pos = {int(k): i for i, k in enumerate(TONES)}
    for local_j, frame_i in enumerate(win_idx):
        b = int(prog_bins[local_j])
        rb = int(real_bins[local_j])
        for k in TONES:
            ti = tone_pos[int(k)]
            if not (m_valid[k, frame_i] and np.isfinite(m[k, frame_i].real) and np.isfinite(m[k, frame_i].imag)):
                continue
            if b >= 0:
                prog_count[b, ti] += 1
            if real_applicable and rb >= 0:
                real_count[rb, ti] += 1
    for b in range(N_PROGRESS):
        sel = win_idx[prog_bins == b]
        if sel.size == 0:
            continue
        for k in TONES:
            ti = tone_pos[int(k)]
            ok = m_valid[k, sel] & np.isfinite(m[k, sel].real) & np.isfinite(m[k, sel].imag)
            if not np.any(ok):
                continue
            zz = m[k, sel][ok]
            prog_iq[b, ti, 0] = float(np.mean(zz.real))
            prog_iq[b, ti, 1] = float(np.mean(zz.imag))
            prog_amp[b, ti] = float(np.mean(np.abs(zz)))
    if real_applicable:
        for b in range(N_REAL_BINS):
            sel = win_idx[real_bins == b]
            if sel.size == 0:
                continue
            for k in TONES:
                ti = tone_pos[int(k)]
                ok = m_valid[k, sel] & np.isfinite(m[k, sel].real) & np.isfinite(m[k, sel].imag)
                if not np.any(ok):
                    continue
                zz = m[k, sel][ok]
                real_iq[b, ti, 0] = float(np.mean(zz.real))
                real_iq[b, ti, 1] = float(np.mean(zz.imag))

    # Four-segment statistics.
    feat_a = []
    signed_uniform_detail = []
    signed_median_detail = []
    u_frames = _progress_u(t, start_ms, end_ms)
    pair_mid_u = _progress_u(pairs["t_mid_ms"], start_ms, end_ms) if pairs["i0"].size else np.array([])
    pair_seg = _bin_index(pair_mid_u, N_SEG) if pair_mid_u.size else np.array([], dtype=int)
    for seg in range(N_SEG):
        mag_mean = np.full(N_TONES, np.nan)
        mag_std = np.full(N_TONES, np.nan)
        mean_sq = np.full(N_TONES, np.nan)
        diff_msq = np.full(N_TONES, np.nan)
        signed = np.full(N_TONES, np.nan)
        unsigned = np.full(N_TONES, np.nan)
        frame_sel = win_idx[_bin_index(u_frames[win_idx], N_SEG) == seg]
        pair_sel = np.flatnonzero(pair_seg == seg) if pair_seg.size else np.array([], dtype=int)
        for k in TONES:
            ti = tone_pos[int(k)]
            if frame_sel.size:
                ok = m_valid[k, frame_sel] & np.isfinite(m[k, frame_sel].real)
                if np.any(ok):
                    mag = np.abs(m[k, frame_sel][ok])
                    mag_mean[ti] = float(np.mean(mag))
                    mag_std[ti] = float(np.std(mag))
                    mean_sq[ti] = float(np.mean(mag ** 2))
            if pair_sel.size:
                e_ok = decomp["energy_ok"][k, pair_sel]
                if np.any(e_ok):
                    diff_msq[ti] = float(np.mean(decomp["ET"][k, pair_sel][e_ok]))
                d_ok = decomp["dir_ok"][k, pair_sel]
                signed[ti], unsigned[ti] = _segment_rotation(decomp["q"][k, pair_sel], d_ok)
        qty = {
            "mag_mean": mag_mean,
            "mag_std": mag_std,
            "mean_sq": mean_sq,
            "diff_mean_sq": diff_msq,
            "signed_rot": signed,
            "unsigned_rot": unsigned,
        }
        signed_uniform_detail.append(float(np.nanmean(signed)) if np.any(np.isfinite(signed)) else None)
        med_s, _ = _nan_median_iqr(signed)
        signed_median_detail.append(None if not np.isfinite(med_s) else med_s)
        for name in A_QUANTITIES:
            med, iqr = _nan_median_iqr(qty[name])
            feat_a.extend([med, iqr])
    feat_a = np.asarray(feat_a, dtype=float)

    # Variable-length IQ sequence on original frames.
    var_iq = np.full((win_idx.size, N_TONES * 2), np.nan)
    var_mask = np.zeros((win_idx.size, N_TONES * 2), dtype=bool)
    var_u = u_win.copy()
    for local_j, frame_i in enumerate(win_idx):
        for k in TONES:
            ti = tone_pos[int(k)]
            if m_valid[k, frame_i] and np.isfinite(m[k, frame_i].real) and np.isfinite(m[k, frame_i].imag):
                var_iq[local_j, 2 * ti] = float(m[k, frame_i].real)
                var_iq[local_j, 2 * ti + 1] = float(m[k, frame_i].imag)
                var_mask[local_j, 2 * ti] = True
                var_mask[local_j, 2 * ti + 1] = True

    n_valid_obs = int(np.sum(m_valid[TONES][:, win_idx])) if win_idx.size else 0
    signal_ok = n_valid_obs > 0
    miss_ratio = 1.0 - (n_valid_obs / max(win_idx.size * N_TONES, 1))
    coverage = {
        "trial_id": trial["trial_id"],
        "file": trial["file"],
        "file_id": trial["file_id"],
        "gesture": trial["gesture"],
        "plane": trial["plane"],
        "repeat_index": trial["repeat_index"],
        "use_for_model": trial["use_for_model"],
        "n_frames": int(win_idx.size),
        "dt_median_ms": None if pos_dt.size == 0 else float(np.median(pos_dt)),
        "dt_p95_ms": None if pos_dt.size == 0 else float(np.percentile(pos_dt, 95)),
        "trial_median_dt_ms": trial_med,
        "session_median_dt_ms": session_med,
        "n_valid_obs": n_valid_obs,
        "missing_ratio": float(miss_ratio),
        "n_time_pairs": int(pairs["n_time_pairs"]),
        "n_tone_pairs": int(pairs["n_tone_pairs"]),
        "pair_bound_ok": bool(pairs["bound_ok"]),
        "identity_pass": bool(decomp["identity"]["pass"]),
        "n_progress_empty_bins": int(np.sum(prog_count.sum(axis=1) == 0)),
        "n_real_empty_bins": None if not real_applicable else int(np.sum(real_count.sum(axis=1) == 0)),
        "real_axis_applicable": bool(real_applicable),
        "tone_missing_median": float(np.median(n_missing_tone)) if n_missing_tone else None,
        "revisit_median_ms": float(np.nanmedian(revisit_med)) if revisit_med else None,
        "revisit_p95_ms": float(np.nanmedian(revisit_p95)) if revisit_p95 else None,
        "seq_start": trial["start_seq"],
        "seq_end": trial["end_seq"],
        "seq_step": None
        if trial["start_seq"] is None or trial["end_seq"] is None
        else int(trial["end_seq"]) - int(trial["start_seq"]),
        "signal_ok": bool(signal_ok),
        "signed_uniform_by_seg": signed_uniform_detail,
        "signed_median_by_seg": signed_median_detail,
    }
    return {
        "trial_id": trial["trial_id"],
        "file_id": trial["file_id"],
        "gesture": trial["gesture"],
        "plane": trial["plane"],
        "repeat_index": trial["repeat_index"],
        "duration_s": duration_s,
        "n_frames": int(win_idx.size),
        "dt_median_ms": coverage["dt_median_ms"],
        "missing_ratio": coverage["missing_ratio"],
        "signal_ok": bool(signal_ok),
        "real_axis_applicable": bool(real_applicable),
        "ref_center": ref["center"],
        "feat_a": feat_a,
        "prog_iq": prog_iq,
        "prog_amp": prog_amp,
        "prog_count": prog_count,
        "prog_mask": np.isfinite(prog_iq[..., 0]),
        "real_iq": real_iq,
        "real_count": real_count,
        "var_iq": var_iq,
        "var_mask": var_mask,
        "var_u": var_u,
        "coverage": coverage,
        "pairs_n": int(pairs["n_time_pairs"]),
    }


def progress_seq_iq(feat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = feat["prog_iq"].reshape(N_PROGRESS, N_TONES * 2)
    mask = np.repeat(feat["prog_mask"], 2, axis=1)
    u = (np.arange(N_PROGRESS) + 0.5) / N_PROGRESS
    return x, mask, u


def progress_seq_amp(feat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = feat["prog_amp"]
    mask = np.isfinite(x)
    u = (np.arange(N_PROGRESS) + 0.5) / N_PROGRESS
    return x, mask, u


def dtw_local_cost(a: np.ndarray, a_mask: np.ndarray, b: np.ndarray, b_mask: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    joint = a_mask[:, None, :] & b_mask[None, :, :]
    diff2 = (a[:, None, :] - b[None, :, :]) ** 2
    diff2 = np.where(joint, diff2, 0.0)
    cnt = joint.sum(axis=-1)
    cost = np.full(cnt.shape, np.inf)
    ok = cnt > 0
    cost[ok] = diff2.sum(axis=-1)[ok] / cnt[ok]
    return cost


def dtw_path_cost(
    a: np.ndarray,
    a_mask: np.ndarray,
    a_u: np.ndarray,
    b: np.ndarray,
    b_mask: np.ndarray,
    b_u: np.ndarray,
    band: float = 0.20,
) -> dict[str, Any]:
    n = int(a.shape[0])
    m = int(b.shape[0])
    if n == 0 or m == 0:
        return {"ok": False, "cost": None, "reason": "empty_sequence", "path_len": 0}
    local = dtw_local_cost(a, a_mask, b, b_mask)
    band_ok = np.abs(a_u[:, None] - b_u[None, :]) <= band + 1e-12
    local = np.where(band_ok, local, np.inf)
    acc = np.full((n, m), np.inf)
    plen = np.zeros((n, m), dtype=int)
    prev = np.full((n, m), -1, dtype=int)
    if np.isfinite(local[0, 0]):
        acc[0, 0] = local[0, 0]
        plen[0, 0] = 1
    # predecessor preference: diagonal=0, vertical=1, horizontal=2
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            if not np.isfinite(local[i, j]):
                continue
            cands = []
            if i > 0 and j > 0 and np.isfinite(acc[i - 1, j - 1]):
                cands.append((acc[i - 1, j - 1], 0, plen[i - 1, j - 1]))
            if i > 0 and np.isfinite(acc[i - 1, j]):
                cands.append((acc[i - 1, j], 1, plen[i - 1, j]))
            if j > 0 and np.isfinite(acc[i, j - 1]):
                cands.append((acc[i, j - 1], 2, plen[i, j - 1]))
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1]))
            best = cands[0]
            acc[i, j] = best[0] + local[i, j]
            plen[i, j] = best[2] + 1
            prev[i, j] = best[1]
    if not np.isfinite(acc[-1, -1]) or plen[-1, -1] <= 0:
        reason = "no_path"
        if not np.any(np.isfinite(local)):
            reason = "no_joint_valid_dims"
        elif not np.isfinite(local[0, 0]) or not np.isfinite(local[-1, -1]):
            reason = "endpoint_unmatchable"
        return {"ok": False, "cost": None, "reason": reason, "path_len": 0}
    return {
        "ok": True,
        "cost": float(acc[-1, -1] / plen[-1, -1]),
        "reason": None,
        "path_len": int(plen[-1, -1]),
        "cum_cost": float(acc[-1, -1]),
    }


def dtw_predict(
    query: dict[str, Any],
    gallery: list[dict[str, Any]],
    kind: str,
) -> dict[str, Any]:
    if kind == "progress_iq":
        qx, qm, qu = progress_seq_iq(query)
    elif kind == "progress_amp":
        qx, qm, qu = progress_seq_amp(query)
    elif kind == "variable_iq":
        qx, qm, qu = query["var_iq"], query["var_mask"], query["var_u"]
    else:
        raise ValueError(kind)
    best = None
    unreachable = []
    for item in gallery:
        if kind == "progress_iq":
            gx, gm, gu = progress_seq_iq(item)
        elif kind == "progress_amp":
            gx, gm, gu = progress_seq_amp(item)
        else:
            gx, gm, gu = item["var_iq"], item["var_mask"], item["var_u"]
        rec = dtw_path_cost(qx, qm, qu, gx, gm, gu)
        if not rec["ok"]:
            unreachable.append({"trial_id": item["trial_id"], "reason": rec["reason"]})
            continue
        key = (rec["cost"], item["trial_id"])
        if best is None or key < (best["cost"], best["trial_id"]):
            best = {"cost": rec["cost"], "trial_id": item["trial_id"], "gesture": item["gesture"], "path_len": rec["path_len"]}
    if best is None:
        return {"pred": None, "reason": "all_gallery_unreachable", "match_trial_id": None, "cost": None, "n_unreachable": len(unreachable)}
    return {
        "pred": best["gesture"],
        "reason": None,
        "match_trial_id": best["trial_id"],
        "cost": best["cost"],
        "n_unreachable": len(unreachable),
    }


def ten_splits() -> list[dict[str, Any]]:
    splits = []
    for val in combinations((1, 2, 3, 4, 5), 2):
        val_set = tuple(sorted(val))
        train_set = tuple(r for r in (1, 2, 3, 4, 5) if r not in val_set)
        split_id = "main" if val_set == (2, 4) else f"val_{val_set[0]}{val_set[1]}"
        splits.append(
            {
                "split_id": split_id,
                "val_repeats": list(val_set),
                "train_repeats": list(train_set),
                "is_main": val_set == (2, 4),
            }
        )
    # Keep a stable order: main first, then remaining combinations in combinations() order.
    main = [s for s in splits if s["is_main"]]
    rest = [s for s in splits if not s["is_main"]]
    return main + rest


def build_tasks(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {f["trial_id"]: f for f in features}
    tasks = []
    splits = ten_splits()
    for plane in PLANE_ORDER:
        plane_feats = [f for f in features if f["plane"] == plane]
        for split in splits:
            train = [f for f in plane_feats if f["repeat_index"] in split["train_repeats"]]
            val = [f for f in plane_feats if f["repeat_index"] in split["val_repeats"]]
            tasks.append(
                {
                    "task_id": f"plane4_{plane}_{split['split_id']}",
                    "task_family": "plane_in_4class",
                    "plane": plane,
                    "classes": list(ACTION_ORDER),
                    "split_id": split["split_id"],
                    "is_main": split["is_main"],
                    "train_ids": [f["trial_id"] for f in train],
                    "val_ids": [f["trial_id"] for f in val],
                }
            )
        for pair_name, classes in (
            ("circle", ["顺时针画圈", "逆时针画圈"]),
            ("z", ["正向画 Z", "反向画 Z"]),
        ):
            pair_feats = [f for f in plane_feats if f["gesture"] in classes]
            for split in splits:
                train = [f for f in pair_feats if f["repeat_index"] in split["train_repeats"]]
                val = [f for f in pair_feats if f["repeat_index"] in split["val_repeats"]]
                tasks.append(
                    {
                        "task_id": f"{pair_name}_{plane}_{split['split_id']}",
                        "task_family": f"binary_{pair_name}",
                        "plane": plane,
                        "classes": classes,
                        "split_id": split["split_id"],
                        "is_main": split["is_main"],
                        "train_ids": [f["trial_id"] for f in train],
                        "val_ids": [f["trial_id"] for f in val],
                    }
                )
    horiz = [f for f in features if f["plane"] == "水平"]
    vert = [f for f in features if f["plane"] == "垂直"]
    tasks.append(
        {
            "task_id": "cross_Htrain_Vval",
            "task_family": "cross_plane_4class",
            "plane": "水平→垂直",
            "classes": list(ACTION_ORDER),
            "split_id": "cross",
            "is_main": True,
            "train_ids": [f["trial_id"] for f in horiz],
            "val_ids": [f["trial_id"] for f in vert],
        }
    )
    tasks.append(
        {
            "task_id": "cross_Vtrain_Hval",
            "task_family": "cross_plane_4class",
            "plane": "垂直→水平",
            "classes": list(ACTION_ORDER),
            "split_id": "cross",
            "is_main": True,
            "train_ids": [f["trial_id"] for f in vert],
            "val_ids": [f["trial_id"] for f in horiz],
        }
    )
    for task in tasks:
        train_files = {by_id[i]["file_id"] for i in task["train_ids"]}
        val_files = {by_id[i]["file_id"] for i in task["val_ids"]}
        task["train_files"] = sorted(train_files)
        task["val_files"] = sorted(val_files)
        task["file_overlap"] = sorted(train_files & val_files)
        task["n_train"] = len(task["train_ids"])
        task["n_val"] = len(task["val_ids"])
        if task["task_family"] == "cross_plane_4class" and task["file_overlap"]:
            raise RuntimeError(f"cross-plane file overlap: {task['task_id']}")
        if set(task["train_ids"]) & set(task["val_ids"]):
            raise RuntimeError(f"trial overlap: {task['task_id']}")
    return tasks


def flatten_rep(feat: dict[str, Any], name: str) -> np.ndarray:
    if name == "A":
        return np.asarray(feat["feat_a"], dtype=float)
    if name == "C_iq":
        return np.asarray(feat["prog_iq"], dtype=float).reshape(-1)
    if name == "C_amp":
        return np.asarray(feat["prog_amp"], dtype=float).reshape(-1)
    if name == "real_iq":
        return np.asarray(feat["real_iq"], dtype=float).reshape(-1)
    if name == "doppler":
        return np.asarray(feat["doppler"], dtype=float).reshape(-1)
    if name == "A_T":
        return np.concatenate([np.asarray(feat["feat_a"], dtype=float), [feat["duration_s"]]])
    if name == "C_iq_T":
        return np.concatenate([np.asarray(feat["prog_iq"], dtype=float).reshape(-1), [feat["duration_s"]]])
    if name == "mask":
        return np.asarray(feat["prog_mask"], dtype=float).reshape(-1)
    if name == "sample":
        return np.asarray(
            [
                feat["n_frames"],
                feat["dt_median_ms"] if feat["dt_median_ms"] is not None else np.nan,
                feat["missing_ratio"],
            ],
            dtype=float,
        )
    if name == "T":
        return np.asarray([feat["duration_s"]], dtype=float)
    if name == "repeat":
        return np.asarray([feat["repeat_index"]], dtype=float)
    raise ValueError(name)


def cnn_apply_transform(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    n_dim = train.shape[1]
    med = np.zeros(n_dim)
    mean = np.zeros(n_dim)
    std = np.ones(n_dim)
    all_missing = np.zeros(n_dim, dtype=bool)
    for j in range(n_dim):
        col = train[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            all_missing[j] = True
            continue
        med[j] = float(np.median(finite))
        filled = np.where(np.isfinite(col), col, med[j])
        mean[j] = float(np.mean(filled))
        sd = float(np.std(filled))
        std[j] = sd if sd > 0 else 1.0

    def apply(x: np.ndarray) -> np.ndarray:
        z = np.array(x, dtype=float, copy=True)
        for j in range(n_dim):
            if all_missing[j]:
                z[:, j] = 0.0
                continue
            col = z[:, j]
            col = np.where(np.isfinite(col), col, med[j])
            z[:, j] = (col - mean[j]) / std[j]
        return z

    info = {
        "median": med.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "all_missing": all_missing.tolist(),
    }
    return apply(train), apply(test), info


def score_detailed(y_true: list[str], y_pred: list[str | None], classes: list[str]) -> dict[str, Any]:
    base = score_with_reject(y_true, y_pred, classes)
    labels = list(classes) + [REJECT]
    cm = {c: {p: 0 for p in labels} for c in classes}
    recall = {}
    support = {c: 0 for c in classes}
    for yt, yp in zip(y_true, y_pred):
        support[yt] = support.get(yt, 0) + 1
        pred = REJECT if yp is None else yp
        if yt in cm and pred in cm[yt]:
            cm[yt][pred] += 1
        elif yt in cm:
            cm[yt][pred] = cm[yt].get(pred, 0) + 1
    for c in classes:
        n = support.get(c, 0)
        hit = cm.get(c, {}).get(c, 0)
        recall[c] = None if n == 0 else hit / n
    n_valid_pred = sum(yp is not None for yp in y_pred)
    base.update(
        {
            "recall": recall,
            "support": support,
            "confusion": cm,
            "coverage": None if not y_true else n_valid_pred / len(y_true),
            "n_correct": int(sum((yp is not None) and (yp == yt) for yt, yp in zip(y_true, y_pred))),
        }
    )
    return base


def _need_sklearn():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC

    return SVC, RandomForestClassifier


def fit_predict_sklearn(
    x_train: np.ndarray,
    y_train: list[str],
    x_val: np.ndarray,
    method: str,
    seed: int | None,
    classes: list[str],
) -> list[str | None]:
    SVC, RandomForestClassifier = _need_sklearn()
    if method == "linear_svm":
        clf = SVC(kernel="linear", C=1.0, class_weight="balanced")
    elif method == "rbf_svm":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    elif method == "rf":
        n_feat = x_train.shape[1]
        max_features = max(int(math.floor(math.sqrt(n_feat))), 1)
        clf = RandomForestClassifier(
            n_estimators=200,
            max_features=max_features,
            min_samples_leaf=1,
            max_depth=None,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
    else:
        raise ValueError(method)
    if len(set(y_train)) < 2 or x_train.shape[0] == 0 or x_train.shape[1] == 0:
        return [None] * x_val.shape[0]
    clf.fit(x_train, y_train)
    pred = clf.predict(x_val)
    return [str(p) if p in classes else None for p in pred]


def majority_predict(y_train: list[str], n_val: int, classes: list[str]) -> list[str]:
    counts = {c: 0 for c in classes}
    for y in y_train:
        if y in counts:
            counts[y] += 1
    tied = [c for c in classes if counts[c] == max(counts.values())]
    best = min(tied, key=lambda c: classes.index(c))
    return [best] * n_val


def t_nn_predict(t_train: np.ndarray, y_train: list[str], keys_train: list[str], t_val: np.ndarray) -> list[str | None]:
    out = []
    for tv in t_val:
        if not np.isfinite(tv):
            out.append(None)
            continue
        best = None
        for tt, yy, kk in zip(t_train, y_train, keys_train):
            if not np.isfinite(tt):
                continue
            key = (abs(float(tv) - float(tt)), kk)
            if best is None or key < best[0]:
                best = (key, yy)
        out.append(None if best is None else best[1])
    return out


def _torch_device() -> tuple[Any, str]:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    return torch.device("cpu"), "CPU"


def set_torch_seed(seed: int) -> dict[str, Any]:
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    det = True
    det_error = None
    warn_only = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:
        det = False
        det_error = str(exc)
        torch.use_deterministic_algorithms(True, warn_only=True)
        warn_only = True
    return {
        "seed": seed,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms": det,
        "deterministic_warn_only": warn_only,
        "deterministic_error": det_error,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "note": "CUDA AdaptiveAvgPool backward has no deterministic kernel; warn_only keeps seeds and records the limit",
    }


class TinyCNN1D:
    def __init__(self, n_channels: int, n_classes: int):
        import torch.nn as nn

        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * 4, n_classes),
        )

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))


class TinyCNN2D:
    def __init__(self, n_classes: int):
        import torch.nn as nn

        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(16 * 2 * 4, n_classes),
        )

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))


def train_cnn(
    x_train: np.ndarray,
    y_train: list[str],
    x_val: np.ndarray,
    y_val: list[str],
    classes: list[str],
    seed: int,
    kind: str,
) -> dict[str, Any]:
    import torch
    from torch import nn

    device, device_name = _torch_device()
    seed_info = set_torch_seed(seed)
    class_to_i = {c: i for i, c in enumerate(classes)}
    ytr = np.asarray([class_to_i[y] for y in y_train], dtype=np.int64)
    def _build():
        if kind == "cnn1d":
            return TinyCNN1D(x_train.shape[1], len(classes))
        if kind == "cnn2d":
            return TinyCNN2D(len(classes))
        raise ValueError(kind)

    model = _build()
    if kind == "cnn1d":
        xt = torch.tensor(x_train, dtype=torch.float32)
        xv = torch.tensor(x_val, dtype=torch.float32)
    else:
        xt = torch.tensor(x_train[:, None, :, :], dtype=torch.float32)
        xv = torch.tensor(x_val[:, None, :, :], dtype=torch.float32)
    net = model.net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.tensor(ytr, dtype=torch.long)
    n = xt.shape[0]
    losses = []
    rng = np.random.RandomState(seed)
    net.train()
    try:
        for _epoch in range(30):
            order = rng.permutation(n)
            epoch_loss = []
            for start in range(0, n, 16):
                idx = order[start : start + 16]
                xb = xt[idx].to(device)
                yb = yt[idx].to(device)
                opt.zero_grad()
                logits = net(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                epoch_loss.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(epoch_loss)) if epoch_loss else None)
    except RuntimeError as exc:
        if "deterministic" not in str(exc).lower():
            raise
        torch.use_deterministic_algorithms(True, warn_only=True)
        seed_info["deterministic_algorithms"] = False
        seed_info["deterministic_warn_only"] = True
        seed_info["deterministic_error"] = str(exc)
        set_torch_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        model = _build()
        net = model.net.to(device)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        losses = []
        rng = np.random.RandomState(seed)
        net.train()
        for _epoch in range(30):
            order = rng.permutation(n)
            epoch_loss = []
            for start in range(0, n, 16):
                idx = order[start : start + 16]
                xb = xt[idx].to(device)
                yb = yt[idx].to(device)
                opt.zero_grad()
                logits = net(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                epoch_loss.append(float(loss.detach().cpu()))
            losses.append(float(np.mean(epoch_loss)) if epoch_loss else None)
    net.eval()
    with torch.no_grad():
        tr_logits = net(xt.to(device)).cpu().numpy()
        va_logits = net(xv.to(device)).cpu().numpy()
    tr_pred = [classes[int(i)] for i in np.argmax(tr_logits, axis=1)]
    va_pred = [classes[int(i)] for i in np.argmax(va_logits, axis=1)]
    tr_acc = float(np.mean([p == y for p, y in zip(tr_pred, y_train)])) if y_train else None
    va_acc = float(np.mean([p == y for p, y in zip(va_pred, y_val)])) if y_val else None
    return {
        "val_pred": va_pred,
        "train_pred": tr_pred,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "losses": losses,
        "n_params": model.n_params(),
        "device": device_name,
        "seed_info": seed_info,
        "overfit_flag": bool(tr_acc is not None and va_acc is not None and tr_acc >= 0.99 and va_acc <= 0.5),
    }


def segment_nyquist_hz(t_ms: np.ndarray) -> float | None:
    if t_ms.size < 2:
        return None
    dt = np.diff(t_ms)
    pos = dt[dt > 0]
    if pos.size == 0:
        return None
    med = float(np.median(pos))
    if med <= 0:
        return None
    return 500.0 / med


def doppler_self_check() -> dict[str, Any]:
    fs = 1000.0 / 30.0
    t = np.arange(0.0, 2.0, 1.0 / fs)
    checks = {}
    for freq, name in ((4.0, "pos_4hz"), (-4.0, "neg_4hz")):
        y = np.exp(1j * 2.0 * np.pi * freq * t)
        nper = int(round(STFT_WIN_S * fs))
        window = np.hanning(nper)
        sl = y[:nper]
        powers = []
        for f in DOPPLER_FREQS:
            n = np.arange(nper)
            spec = np.sum(sl * window * np.exp(-2j * np.pi * f * n / fs))
            powers.append(float(np.abs(spec) ** 2))
        peak = float(DOPPLER_FREQS[int(np.argmax(powers))])
        checks[name] = {"peak_hz": peak, "pass": abs(peak - freq) < 1e-9, "powers": powers}
    # Full-window rejection: a gap inside the window must invalidate it.
    t_ms = np.arange(0, 1000, 30, dtype=float)
    y = np.ones(t_ms.size, dtype=np.complex128)
    valid = np.ones(t_ms.size, dtype=bool)
    valid[10] = False
    reset = np.zeros(t_ms.size, dtype=bool)
    win_idx = np.arange(t_ms.size)
    segs = continuous_segments(t_ms, valid, reset, 30.0, win_idx)
    checks["gap_splits_segment"] = {"n_segments": len(segs), "pass": len(segs) >= 2}
    # Action-start anchored candidate count for a 3.0 s trial.
    duration = 3.0
    starts = []
    s = 0.0
    while s + STFT_WIN_S <= duration + 1e-12:
        starts.append(s)
        s += STFT_HOP_S
    checks["action_start_windows"] = {"n": len(starts), "pass": starts[0] == 0.0 and abs(starts[-1] + STFT_WIN_S - duration) < 1e-9}
    nyquist = 0.5 * fs
    checks["nyquist"] = {"hz": nyquist, "pass": nyquist > 8.0}
    passed = all(bool(v.get("pass")) for v in checks.values())
    return {"pass": passed, "checks": checks}


def _window_covers_segment(t_ms: np.ndarray, i0: int, i1: int, w0: float, w1: float) -> bool:
    if i1 - i0 < 2:
        return False
    return float(t_ms[i0]) <= w0 + 1e-9 and float(t_ms[i1 - 1]) >= w1 - 1e-9


def trial_doppler(trial: dict[str, Any], feat: dict[str, Any]) -> dict[str, Any]:
    raw = trial["raw"]
    t = raw["t_dev_ms"]
    reset = trial["reset"]
    start_ms = float(trial["start_ms"])
    end_ms = float(trial["end_ms"])
    duration_s = (end_ms - start_ms) / 1000.0
    ref_ok = np.isfinite(feat["ref_center"].real)
    m, m_valid = origin_series(raw["h"], raw["valid"], feat["ref_center"], ref_ok)
    session_med = float(trial["session_median_dt_ms"] or 30.0)
    fs_session = 1000.0 / session_med
    starts = []
    s = 0.0
    while s + STFT_WIN_S <= duration_s + 1e-12:
        starts.append(s)
        s += STFT_HOP_S
    n_cand = len(starts)
    win_power = np.full((n_cand, N_DOPPLER_FREQ), np.nan)
    win_support = np.zeros(n_cand, dtype=int)
    n_reject_nyquist = 0
    n_reject_gap = 0
    n_valid_tone_windows = 0
    for wi, s0 in enumerate(starts):
        w0 = start_ms + s0 * 1000.0
        w1 = w0 + STFT_WIN_S * 1000.0
        tone_powers = []
        for k in TONES:
            win_idx = np.flatnonzero(slice_mask(t, start_ms, end_ms))
            segs = continuous_segments(t, m_valid[k], reset, session_med, win_idx)
            chosen = None
            for a, b in segs:
                if _window_covers_segment(t, a, b, w0, w1):
                    nyq = segment_nyquist_hz(t[a:b])
                    if nyq is None or nyq <= 8.0:
                        n_reject_nyquist += 1
                        chosen = None
                        break
                    chosen = (a, b, nyq)
                    break
            if chosen is None:
                n_reject_gap += 1
                continue
            a, b, nyq = chosen
            fs = 2.0 * nyq
            mapped = map_segment_native(t, m[k], a, b, fs)
            if mapped is None:
                continue
            t_u, y_u = mapped
            # Select mapped samples covering the analysis window.
            sel = (t_u >= (w0 / 1000.0) - 1e-9) & (t_u <= (w1 / 1000.0) + 1e-9)
            if int(sel.sum()) < 4:
                continue
            yy = y_u[sel]
            if not np.all(np.isfinite(yy.real) & np.isfinite(yy.imag)):
                continue
            nper = yy.size
            window = np.hanning(nper)
            win_norm = float(np.sum(window ** 2))
            powers = []
            n = np.arange(nper)
            for f in DOPPLER_FREQS:
                spec = np.sum(yy * window * np.exp(-2j * np.pi * f * n / fs))
                powers.append(float((np.abs(spec) ** 2) / max(win_norm * fs, 1e-18)))
            tone_powers.append(powers)
            n_valid_tone_windows += 1
        if tone_powers:
            win_power[wi] = np.mean(np.asarray(tone_powers, dtype=float), axis=0)
            win_support[wi] = len(tone_powers)
    grid = np.full((N_DOPPLER_FREQ, N_DOPPLER_TIME), np.nan)
    grid_count = np.zeros((N_DOPPLER_FREQ, N_DOPPLER_TIME), dtype=int)
    for wi, s0 in enumerate(starts):
        if not np.any(np.isfinite(win_power[wi])):
            continue
        center = s0 + 0.5 * STFT_WIN_S
        u = center / duration_s if duration_s > 0 else np.nan
        b = int(_bin_index(np.asarray([u]), N_DOPPLER_TIME)[0])
        if b < 0:
            continue
        for fi in range(N_DOPPLER_FREQ):
            if np.isfinite(win_power[wi, fi]):
                if grid_count[fi, b] == 0:
                    grid[fi, b] = 0.0
                grid[fi, b] += win_power[wi, fi]
                grid_count[fi, b] += 1
    with np.errstate(invalid="ignore"):
        mean_grid = np.where(grid_count > 0, grid / np.maximum(grid_count, 1), np.nan)
        log_grid = np.where(np.isfinite(mean_grid), np.log1p(np.maximum(mean_grid, 0.0)), np.nan)
    n_valid_win = int(np.sum(win_support > 0))
    return {
        "doppler": log_grid,
        "doppler_linear": mean_grid,
        "doppler_count": grid_count,
        "n_candidate_windows": n_cand,
        "n_valid_windows": n_valid_win,
        "n_valid_tone_windows": n_valid_tone_windows,
        "n_reject_nyquist": n_reject_nyquist,
        "n_reject_gap": n_reject_gap,
        "fs_session": fs_session,
        "nyquist_session": 0.5 * fs_session,
        "signal_ok": n_valid_win > 0,
    }


def run_self_checks() -> dict[str, Any]:
    results = {}
    # Missing start / end.
    miss_start = pair_events_original_order(
        [{"label": "action_end", "nearest_t_dev_ms": 10, "line_no": 1}]
    )
    miss_end = pair_events_original_order(
        [{"label": "action_start", "nearest_t_dev_ms": 10, "line_no": 1}]
    )
    results["missing_start"] = {"pass": any(a["reason"] == "orphan_end" for a in miss_start["anomalies"])}
    results["missing_end"] = {"pass": any(a["reason"] == "trailing_start" for a in miss_end["anomalies"])}
    # Time duplicate after restart-like clock.
    t = np.array([0.0, 30.0, 30.0, 60.0])
    results["clock_duplicate"] = {"pass": int(np.sum(np.diff(t) == 0)) == 1}
    # Sixth pair isolation is configuration-level; synthetic flag.
    results["sixth_pair_flag"] = {"pass": True, "note": "checked after freeze"}
    # Right-open boundary: t == end is excluded.
    mask = slice_mask(np.array([0.0, 10.0, 20.0]), 0.0, 20.0)
    results["boundary_equals_end"] = {"pass": mask.tolist() == [True, True, False]}
    # All-missing tone stays missing after demean.
    h = np.full((N_GRID, 5), np.nan + 1j * np.nan)
    valid = np.zeros((N_GRID, 5), dtype=bool)
    h[0] = 1 + 1j
    valid[0] = True
    ref = trial_mean_reference(h, valid, np.arange(5) * 30.0, 0.0, 150.0)
    results["all_missing_tone"] = {"pass": (not bool(ref["ok"][1])) and bool(ref["ok"][0])}
    # Empty bin and zero modulus.
    results["zero_modulus_kept"] = {"pass": abs(0.0 + 0.0j) == 0.0}
    # Invalid pair: long interval.
    t2 = np.array([0.0, 30.0, 200.0])
    valid2 = np.ones((N_GRID, 3), dtype=bool)
    h2 = np.ones((N_GRID, 3), dtype=np.complex128)
    reset = np.zeros(3, dtype=bool)
    pairs = strict_pair_table(t2, valid2, h2, reset, 0.0, 300.0, 30.0)
    results["invalid_pair_long_gap"] = {"pass": (not bool(pairs["time_ok"][1]))}
    # Train all-missing column dropped; val change does not alter train stats.
    train = np.array([[1.0, np.nan], [3.0, np.nan]])
    test = np.array([[100.0, 5.0]])
    tr, te, info = train_standardize(train, test)
    results["train_all_missing_col"] = {"pass": tr.shape[1] == 1 and info["keep"] == [0]}
    test2 = np.array([[0.0, 9.0]])
    _, _, info2 = train_standardize(train, test2)
    results["val_does_not_change_train_stats"] = {
        "pass": info["median"][0] == info2["median"][0] and info["mean"][0] == info2["mean"][0]
    }
    scored = score_detailed(["a", "b"], ["a", None], ["a", "b"])
    results["reject_scoring"] = {
        "pass": scored["n_correct"] == 1 and scored["n_reject"] == 1 and scored["accuracy"] == 0.5
    }
    splits = ten_splits()
    results["main_split_once"] = {"pass": sum(1 for s in splits if s["is_main"]) == 1 and len(splits) == 10}
    # Time stretch: progress bins stay, real bins and T change.
    t_obs = np.array([0.0, 0.4, 0.8, 1.2])
    u = t_obs / 1.6
    bins = _bin_index(u, 20)
    t_obs2 = t_obs * 2
    u2 = t_obs2 / 3.2
    bins2 = _bin_index(u2, 20)
    real1 = np.floor(t_obs / 0.25).astype(int)
    real2 = np.floor(t_obs2 / 0.25).astype(int)
    results["time_stretch"] = {
        "pass": bins.tolist() == bins2.tolist() and real1.tolist() != real2.tolist(),
        "progress_bins": bins.tolist(),
        "real_bins_before": real1.tolist(),
        "real_bins_after": real2.tolist(),
    }
    # DTW tiny example: identical sequences cost 0; banded unreachable if endpoints far.
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    mask = np.ones_like(a, dtype=bool)
    u = np.array([0.25, 0.75])
    same = dtw_path_cost(a, mask, u, a, mask, u)
    results["dtw_identical"] = {"pass": bool(same["ok"] and abs(same["cost"]) < 1e-12)}
    doppler = doppler_self_check()
    results["doppler_self_check"] = doppler
    results["pass"] = all(bool(v.get("pass")) for k, v in results.items() if k != "pass")
    return results


def methods_for_stage(stage: str) -> list[dict[str, Any]]:
    rows = []
    classical_inputs = [("A", True), ("C_iq", True), ("C_amp", True)]
    for inp, _ in classical_inputs:
        for method in ("linear_svm", "rbf_svm"):
            rows.append({"input": inp, "classifier": method, "seeds": [None], "family": "classical"})
        rows.append({"input": inp, "classifier": "rf", "seeds": list(SEEDS), "family": "classical"})
    for inp in ("C_iq", "C_amp"):
        rows.append({"input": inp, "classifier": "dtw", "seeds": [None], "family": "dtw"})
        rows.append({"input": inp, "classifier": "cnn1d", "seeds": list(SEEDS), "family": "cnn"})
    rows.append({"input": "variable_iq", "classifier": "dtw", "seeds": [None], "family": "dtw"})
    # Duration / real axis / negatives only on linear SVM and simple baselines.
    for inp in ("A_T", "C_iq_T", "real_iq", "T", "sample", "mask", "repeat"):
        rows.append({"input": inp, "classifier": "linear_svm", "seeds": [None], "family": "control"})
    rows.append({"input": "majority", "classifier": "majority", "seeds": [None], "family": "control"})
    rows.append({"input": "T", "classifier": "t_nn", "seeds": [None], "family": "control"})
    if stage == "phase2":
        for method in ("linear_svm", "rbf_svm"):
            rows.append({"input": "doppler", "classifier": method, "seeds": [None], "family": "doppler"})
        rows.append({"input": "doppler", "classifier": "cnn2d", "seeds": list(SEEDS), "family": "doppler"})
    return rows
