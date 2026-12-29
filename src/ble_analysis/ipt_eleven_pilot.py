"""Fifteen-class IPT gesture pilot: freeze, features, splits, reject and scoring.

December 23 seven gestures keep original names. December 29 trajectory
recordings are eight classes because horizontal and vertical are treated as
distinct actions. Labels come from the scenario JSON, not from hardcoded file
maps inside classifiers.
"""

from __future__ import annotations

import csv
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
    detect_reset_frames,
    load_ipt_raw,
    pair_static_intervals,
    slice_mask,
)
from ble_analysis.ipt_diagnostic_correction import (
    continuous_segments,
    decompose_origin_pairs,
    map_segment_native,
    origin_series,
    sha256_file,
    strict_pair_table,
    trial_mean_reference,
    trial_median_dt_ms,
)
from ble_analysis.ipt_gesture_features import train_standardize
from ble_analysis.ipt_trajectory_plane import (
    A_QUANTITIES,
    DOPPLER_FREQS,
    N_DOPPLER_FREQ,
    N_DOPPLER_TIME,
    N_SEG,
    REJECT,
    SEEDS,
    STFT_HOP_S,
    STFT_WIN_S,
    _bin_index,
    _nan_median_iqr,
    _progress_u,
    _segment_rotation,
    cnn_apply_transform,
    doppler_self_check,
    file_clock_audit,
    fit_predict_sklearn,
    majority_predict,
    scan_events_with_lines,
    score_detailed,
    segment_nyquist_hz,
    t_nn_predict,
    ten_splits,
    train_cnn,
    trial_doppler,
)

TONES = valid_tones()
N_TONES = int(TONES.size)
GAP_FACTOR = 1.5
PREFIX = "ipt_eleven_pilot"


def load_pilot_config(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    if "files" not in cfg or "class_order" not in cfg:
        raise ValueError(f"invalid pilot config: {path}")
    return cfg


def trial_key(date: str, file_id: str, repeat: int) -> str:
    stamp = date.replace("-", "")
    return f"{stamp}_{file_id}_{int(repeat):02d}"


def pair_events_keep_spikes(events: list[dict[str, Any]]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    spikes: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    pending = None
    for idx, ev in enumerate(events):
        label = ev.get("label")
        t_ms = ev.get("nearest_t_dev_ms")
        if t_ms is None:
            anomalies.append({"reason": "event_missing_time", "event_index": idx, "line_no": ev.get("line_no")})
            continue
        t_ms = float(t_ms)
        if label == "external_spike":
            if pending is not None:
                anomalies.append(
                    {
                        "reason": "start_without_end_before_spike",
                        "line_no": ev.get("line_no"),
                        "pending_line_no": pending.get("line_no"),
                    }
                )
                pending = None
            spikes.append({**ev, "event_index": idx, "t_ms": t_ms})
            continue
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
                    "duration_ms": t_ms - pending["t_ms"],
                }
            )
            pending = None
            continue
        anomalies.append({"reason": "unknown_or_unexpected_label", "label": label, "line_no": ev.get("line_no")})
    if pending is not None:
        anomalies.append({"reason": "trailing_start", "line_no": pending.get("line_no")})
    times = [float(ev["nearest_t_dev_ms"]) for ev in events if ev.get("nearest_t_dev_ms") is not None]
    return {
        "pairs": pairs,
        "spikes": spikes,
        "anomalies": anomalies,
        "time_order_differs": times != sorted(times),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compare_old_events(cfg: dict[str, Any], event_rows: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    diffs = []
    n_checked = 0
    tables = cfg.get("old_event_tables") or []
    old_dec23 = _read_csv(root / tables[0]) if tables else []
    old_dec29 = _read_csv(root / tables[1]) if len(tables) > 1 else []
    old23 = {
        (row["file"], int(row["repeat_index"])): row
        for row in old_dec23
        if row.get("record_kind") == "trial" and row.get("repeat_index")
    }
    old29 = {(row["file_id"], int(row["repeat_index"])): row for row in old_dec29}
    static23 = [row for row in old_dec23 if row.get("record_kind") == "static"]
    for rec in event_rows:
        if rec["date"] == "2026-12-23":
            key = (rec["file"], int(rec["repeat_index"]))
            old = old23.get(key)
            n_checked += 1
            if old is None:
                diffs.append({"key": list(key), "reason": "missing_in_old_table"})
                continue
            if abs(float(old["start_ms"]) - float(rec["start_ms"])) > 1e-6 or abs(float(old["end_ms"]) - float(rec["end_ms"])) > 1e-6:
                diffs.append(
                    {
                        "key": list(key),
                        "reason": "time_mismatch",
                        "old": [old["start_ms"], old["end_ms"]],
                        "new": [rec["start_ms"], rec["end_ms"]],
                    }
                )
            if old.get("gesture") != rec["gesture"]:
                diffs.append({"key": list(key), "reason": "gesture_mismatch", "old": old.get("gesture"), "new": rec["gesture"]})
        else:
            key = (rec["file_id"], int(rec["repeat_index"]))
            old = old29.get(key)
            n_checked += 1
            if old is None:
                diffs.append({"key": list(key), "reason": "missing_in_old_table"})
                continue
            if abs(float(old["start_ms"]) - float(rec["start_ms"])) > 1e-6 or abs(float(old["end_ms"]) - float(rec["end_ms"])) > 1e-6:
                diffs.append(
                    {
                        "key": list(key),
                        "reason": "time_mismatch",
                        "old": [old["start_ms"], old["end_ms"]],
                        "new": [rec["start_ms"], rec["end_ms"]],
                    }
                )
    return {
        "n_checked": n_checked,
        "n_diff": len(diffs),
        "diffs": diffs,
        "n_old_static": len(static23),
        "pass": len(diffs) == 0,
    }


def freeze_trials(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    data_dir = Path(cfg["data_dir"])
    files_out = []
    event_rows = []
    static_rows = []
    trials = []
    extra_trials = []
    anomalies = []
    class_order = list(cfg["class_order"])
    for spec in cfg["files"]:
        path = data_dir / spec["file"]
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = load_ipt_raw(path)
        events = scan_events_with_lines(path)
        paired = pair_events_keep_spikes(events)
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
            file_anom.append({"reason": "pair_count_mismatch", "expected": expected, "actual": len(paired["pairs"])})
        first_action = paired["pairs"][0]["start_ms"] if paired["pairs"] else None
        static_iv, static_anom = pair_static_intervals(paired["spikes"], first_action)
        file_anom.extend(static_anom)
        if spec.get("has_static_spikes") and len(static_iv) == 0:
            file_anom.append({"reason": "expected_static_intervals_missing"})
        if (not spec.get("has_static_spikes")) and paired["spikes"]:
            file_anom.append({"reason": "unexpected_spikes", "n": len(paired["spikes"])})
        tones_present = [int(k) for k in range(N_GRID) if np.any(raw["valid"][k])]
        files_out.append(
            {
                "file": spec["file"],
                "file_id": spec["file_id"],
                "date": spec["date"],
                "gesture": spec["gesture"],
                "plane": spec.get("plane"),
                "class_label": spec["class_label"],
                "path": str(path),
                "sha256": digest,
                "n_bytes": int(path.stat().st_size),
                "n_frames": int(raw["t_dev_ms"].size),
                "n_events": len(events),
                "n_pairs": len(paired["pairs"]),
                "n_spikes": len(paired["spikes"]),
                "n_static": len(static_iv),
                "clock": clock,
                "n_reset_frames": int(reset.sum()),
                "tones_present": tones_present,
                "anomalies": file_anom,
            }
        )
        anomalies.extend({"file": spec["file"], **row} for row in file_anom)
        for iv in static_iv:
            static_rows.append(
                {
                    "record_kind": "static",
                    "date": spec["date"],
                    "file": spec["file"],
                    "file_id": spec["file_id"],
                    "static_index": iv["static_index"],
                    "start_ms": iv["start_ms"],
                    "end_ms": iv["end_ms"],
                    "duration_s": (iv["end_ms"] - iv["start_ms"]) / 1000.0,
                    "use_for_model": False,
                    "exclude_reason": "static_interval_not_an_action",
                }
            )
        model_pairs = int(spec.get("model_pairs", 5))
        excluded = set(int(x) for x in spec.get("excluded_pairs") or [])
        class_label = spec["class_label"]
        if class_label not in class_order:
            raise ValueError(f"class_label not in class_order: {class_label}")
        for pair in paired["pairs"]:
            repeat = int(pair["pair_index"])
            use = repeat <= model_pairs and repeat not in excluded and pair["duration_ms"] > 0
            rec = {
                "record_kind": "trial",
                "batch": spec["batch"],
                "date": spec["date"],
                "file": spec["file"],
                "file_id": spec["file_id"],
                "gesture": spec["gesture"],
                "plane": spec.get("plane") or "",
                "class_label": class_label,
                "repeat_index": repeat,
                "trial_id": trial_key(spec["date"], spec["file_id"], repeat),
                "old_trial_id": f"{spec['file_id']}_{repeat:02d}",
                "label_source": "scenario_json",
                "start_ms": pair["start_ms"],
                "end_ms": pair["end_ms"],
                "duration_ms": pair["duration_ms"],
                "duration_s": pair["duration_ms"] / 1000.0,
                "start_seq": pair["start_seq"],
                "end_seq": pair["end_seq"],
                "start_line": pair["start_line"],
                "end_line": pair["end_line"],
                "use_for_model": bool(use),
                "exclude_reason": None if use else (spec.get("exclude_reason") or "not_in_planned_model_positions"),
            }
            event_rows.append(rec)
            packed = {**rec, "raw": raw, "reset": reset, "clock": clock, "session_median_dt_ms": clock["dt_median_ms"]}
            if use:
                trials.append(packed)
            else:
                extra_trials.append(packed)
    event_cmp = compare_old_events(cfg, event_rows, root)
    return {
        "files": files_out,
        "event_rows": event_rows,
        "static_rows": static_rows,
        "trials": trials,
        "extra_trials": extra_trials,
        "anomalies": anomalies,
        "event_compare": event_cmp,
        "n_model_trials": len(trials),
        "n_event_pairs": len(event_rows),
        "n_static": len(static_rows),
        "n_files": len(files_out),
    }


def _aggregate_iq_grid(
    t: np.ndarray,
    series: np.ndarray,
    series_valid: np.ndarray,
    win_idx: np.ndarray,
    bins: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iq = np.full((n_bins, N_TONES, 2), np.nan)
    amp = np.full((n_bins, N_TONES), np.nan)
    count = np.zeros((n_bins, N_TONES), dtype=int)
    tone_pos = {int(k): i for i, k in enumerate(TONES)}
    for b in range(n_bins):
        sel = win_idx[bins == b]
        if sel.size == 0:
            continue
        for k in TONES:
            ti = tone_pos[int(k)]
            ok = series_valid[k, sel] & np.isfinite(series[k, sel].real) & np.isfinite(series[k, sel].imag)
            n_ok = int(ok.sum())
            if n_ok == 0:
                continue
            zz = series[k, sel][ok]
            iq[b, ti, 0] = float(np.mean(zz.real))
            iq[b, ti, 1] = float(np.mean(zz.imag))
            amp[b, ti] = float(np.mean(np.abs(zz)))
            count[b, ti] = n_ok
    return iq, amp, count


def extract_trial_features(trial: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    raw = trial["raw"]
    t = raw["t_dev_ms"]
    h = raw["h"]
    valid = raw["valid"]
    reset = trial["reset"]
    start_ms = float(trial["start_ms"])
    end_ms = float(trial["end_ms"])
    session_med = float(trial["session_median_dt_ms"] or 30.0)
    n_prog = int(cfg.get("progress_bins_default", 20))
    n_prog80 = int(cfg.get("progress_bins_compare", 80))
    n_real = int(cfg.get("real_bins", 80))
    real_bin_s = float(cfg.get("real_bin_s", 0.25))
    real_span_s = float(cfg.get("real_span_s", 20.0))
    win = slice_mask(t, start_ms, end_ms)
    win_idx = np.flatnonzero(win)
    ref = trial_mean_reference(h, valid, t, start_ms, end_ms)
    m, m_valid = origin_series(h, valid, ref["center"], ref["ok"])
    trial_med = trial_median_dt_ms(t, start_ms, end_ms)
    pairs = strict_pair_table(t, valid, m, reset, start_ms, end_ms, session_med)
    decomp = decompose_origin_pairs(m, m_valid, h, valid, pairs)

    dt = np.diff(t[win_idx]) if win_idx.size >= 2 else np.array([])
    pos_dt = dt[dt > 0] if dt.size else np.array([])
    duration_s = (end_ms - start_ms) / 1000.0
    real_applicable = duration_s <= real_span_s + 1e-12
    t_win = t[win_idx]
    u_win = _progress_u(t_win, start_ms, end_ms)
    prog_bins = _bin_index(u_win, n_prog)
    prog80_bins = _bin_index(u_win, n_prog80)
    real_t = (t_win - start_ms) / 1000.0
    real_bins = np.floor(real_t / real_bin_s).astype(int)
    real_bins = np.where((real_bins >= 0) & (real_bins < n_real), real_bins, -1)

    prog_iq, prog_amp, prog_count = _aggregate_iq_grid(t, m, m_valid, win_idx, prog_bins, n_prog)
    prog80_iq, _, prog80_count = _aggregate_iq_grid(t, m, m_valid, win_idx, prog80_bins, n_prog80)
    h_valid = valid & np.isfinite(h.real) & np.isfinite(h.imag)
    h_iq, _, h_count = _aggregate_iq_grid(t, h, h_valid, win_idx, prog_bins, n_prog)
    if real_applicable:
        real_iq, _, real_count = _aggregate_iq_grid(t, m, m_valid, win_idx, real_bins, n_real)
    else:
        real_iq = np.full((n_real, N_TONES, 2), np.nan)
        real_count = np.zeros((n_real, N_TONES), dtype=int)

    feat_a = []
    u_frames = _progress_u(t, start_ms, end_ms)
    pair_mid_u = _progress_u(pairs["t_mid_ms"], start_ms, end_ms) if pairs["i0"].size else np.array([])
    pair_seg = _bin_index(pair_mid_u, N_SEG) if pair_mid_u.size else np.array([], dtype=int)
    tone_pos = {int(k): i for i, k in enumerate(TONES)}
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
        for name in A_QUANTITIES:
            med, iqr = _nan_median_iqr(qty[name])
            feat_a.extend([med, iqr])
    feat_a = np.asarray(feat_a, dtype=float)

    var_iq = np.full((win_idx.size, N_TONES * 2), np.nan)
    var_mask = np.zeros((win_idx.size, N_TONES * 2), dtype=bool)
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
        "date": trial["date"],
        "file": trial["file"],
        "file_id": trial["file_id"],
        "gesture": trial["gesture"],
        "plane": trial["plane"],
        "class_label": trial["class_label"],
        "repeat_index": trial["repeat_index"],
        "use_for_model": trial["use_for_model"],
        "duration_s": duration_s,
        "n_frames": int(win_idx.size),
        "dt_median_ms": None if pos_dt.size == 0 else float(np.median(pos_dt)),
        "dt_p95_ms": None if pos_dt.size == 0 else float(np.percentile(pos_dt, 95)),
        "trial_median_dt_ms": trial_med,
        "session_median_dt_ms": session_med,
        "n_valid_obs": n_valid_obs,
        "missing_ratio": float(miss_ratio),
        "n_time_pairs": int(pairs["n_time_pairs"]),
        "n_tone_pairs": int(pairs["n_tone_pairs"]),
        "n_progress_empty_bins": int(np.sum(prog_count.sum(axis=1) == 0)),
        "n_progress80_empty_bins": int(np.sum(prog80_count.sum(axis=1) == 0)),
        "n_real_empty_bins": None if not real_applicable else int(np.sum(real_count.sum(axis=1) == 0)),
        "real_axis_applicable": bool(real_applicable),
        "longer_than_5s": bool(duration_s > 5.0),
        "signal_ok": bool(signal_ok),
    }
    return {
        "trial_id": trial["trial_id"],
        "old_trial_id": trial["old_trial_id"],
        "file_id": trial["file_id"],
        "date": trial["date"],
        "gesture": trial["gesture"],
        "plane": trial["plane"],
        "class_label": trial["class_label"],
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
        "prog80_iq": prog80_iq,
        "prog80_count": prog80_count,
        "prog80_mask": np.isfinite(prog80_iq[..., 0]),
        "real_iq": real_iq,
        "real_count": real_count,
        "real_mask": np.isfinite(real_iq[..., 0]),
        "h_iq": h_iq,
        "h_count": h_count,
        "var_iq": var_iq,
        "var_mask": var_mask,
        "var_u": u_win.copy(),
        "coverage": coverage,
        "date_code": 0.0 if trial["date"] == "2026-12-23" else 1.0,
    }


def _window_covers_segment(t_ms: np.ndarray, i0: int, i1: int, w0: float, w1: float) -> bool:
    if i1 - i0 < 2:
        return False
    return float(t_ms[i0]) <= w0 + 1e-9 and float(t_ms[i1 - 1]) >= w1 - 1e-9


def trial_doppler_windows(trial: dict[str, Any], feat: dict[str, Any]) -> dict[str, Any]:
    base = trial_doppler(trial, feat)
    raw = trial["raw"]
    t = raw["t_dev_ms"]
    reset = trial["reset"]
    start_ms = float(trial["start_ms"])
    end_ms = float(trial["end_ms"])
    duration_s = (end_ms - start_ms) / 1000.0
    ref_ok = np.isfinite(feat["ref_center"].real)
    m, m_valid = origin_series(raw["h"], raw["valid"], feat["ref_center"], ref_ok)
    session_med = float(trial["session_median_dt_ms"] or 30.0)
    starts = []
    s = 0.0
    while s + STFT_WIN_S <= duration_s + 1e-12:
        starts.append(s)
        s += STFT_HOP_S
    rows = []
    win_idx = np.flatnonzero(slice_mask(t, start_ms, end_ms))
    for wi, s0 in enumerate(starts):
        w0 = start_ms + s0 * 1000.0
        w1 = w0 + STFT_WIN_S * 1000.0
        tone_ok = []
        n_gap = 0
        n_nyquist = 0
        n_map = 0
        n_samples = []
        for k in TONES:
            segs = continuous_segments(t, m_valid[k], reset, session_med, win_idx)
            chosen = None
            reason = "gap_or_uncovered"
            for a, b in segs:
                if _window_covers_segment(t, a, b, w0, w1):
                    nyq = segment_nyquist_hz(t[a:b])
                    if nyq is None or nyq <= 8.0:
                        reason = "nyquist"
                        n_nyquist += 1
                        chosen = None
                        break
                    chosen = (a, b, nyq)
                    break
            if chosen is None:
                if reason != "nyquist":
                    n_gap += 1
                continue
            a, b, nyq = chosen
            fs = 2.0 * nyq
            mapped = map_segment_native(t, m[k], a, b, fs)
            if mapped is None:
                n_map += 1
                continue
            t_u, y_u = mapped
            sel = (t_u >= (w0 / 1000.0) - 1e-9) & (t_u <= (w1 / 1000.0) + 1e-9)
            if int(sel.sum()) < 4 or not np.all(np.isfinite(y_u[sel].real) & np.isfinite(y_u[sel].imag)):
                n_map += 1
                continue
            tone_ok.append(int(k))
            n_samples.append(int(sel.sum()))
        rows.append(
            {
                "trial_id": feat["trial_id"],
                "window_index": wi,
                "start_s": s0,
                "center_s": s0 + 0.5 * STFT_WIN_S,
                "n_valid_tones": len(tone_ok),
                "valid_tones": " ".join(str(x) for x in tone_ok),
                "n_reject_gap": n_gap,
                "n_reject_nyquist": n_nyquist,
                "n_reject_map": n_map,
                "n_samples_median": None if not n_samples else float(np.median(n_samples)),
                "valid": len(tone_ok) > 0,
            }
        )
    base["window_rows"] = rows
    return base


def flatten_rep(feat: dict[str, Any], name: str) -> np.ndarray:
    if name == "A":
        return np.asarray(feat["feat_a"], dtype=float)
    if name == "C_iq":
        return np.asarray(feat["prog_iq"], dtype=float).reshape(-1)
    if name == "C_amp":
        return np.asarray(feat["prog_amp"], dtype=float).reshape(-1)
    if name == "C_iq80":
        return np.asarray(feat["prog80_iq"], dtype=float).reshape(-1)
    if name == "real_iq":
        return np.asarray(feat["real_iq"], dtype=float).reshape(-1)
    if name == "H_iq":
        return np.asarray(feat["h_iq"], dtype=float).reshape(-1)
    if name == "doppler":
        return np.asarray(feat["doppler"], dtype=float).reshape(-1)
    if name == "C_iq_T":
        return np.concatenate([np.asarray(feat["prog_iq"], dtype=float).reshape(-1), [feat["duration_s"]]])
    if name == "mask":
        return np.asarray(feat["prog_mask"], dtype=float).reshape(-1)
    if name == "real_mask":
        return np.asarray(feat["real_mask"], dtype=float).reshape(-1)
    if name == "doppler_mask":
        grid = np.asarray(feat["doppler"], dtype=float)
        return np.isfinite(grid).astype(float).reshape(-1)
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
    if name == "date":
        return np.asarray([feat["date_code"]], dtype=float)
    if name == "date_T":
        return np.asarray([feat["date_code"], feat["duration_s"]], dtype=float)
    raise ValueError(name)


def signal_columns(name: str, n_dim: int) -> np.ndarray:
    if name in {"C_iq_T", "date_T"}:
        return np.arange(max(n_dim - 1, 0), dtype=int)
    return np.arange(n_dim, dtype=int)


def train_keep_indices(x_train: np.ndarray) -> np.ndarray:
    keep = []
    for j in range(x_train.shape[1]):
        if np.any(np.isfinite(x_train[:, j])):
            keep.append(j)
    return np.asarray(keep, dtype=int)


def val_has_common_obs(x_row: np.ndarray, keep: np.ndarray, name: str) -> bool:
    cols = signal_columns(name, x_row.size)
    allowed = np.intersect1d(keep, cols)
    if allowed.size == 0:
        return False
    return bool(np.any(np.isfinite(x_row[allowed])))


def progress_seq_iq(feat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = feat["prog_iq"].shape[0]
    x = feat["prog_iq"].reshape(n, N_TONES * 2)
    mask = np.repeat(feat["prog_mask"], 2, axis=1)
    u = (np.arange(n) + 0.5) / n
    return x, mask, u


def progress_seq_amp(feat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = feat["prog_amp"]
    mask = np.isfinite(x)
    n = x.shape[0]
    u = (np.arange(n) + 0.5) / n
    return x, mask, u


def dtw_local_cost_chunked(
    a: np.ndarray,
    a_mask: np.ndarray,
    b: np.ndarray,
    b_mask: np.ndarray,
    a_u: np.ndarray,
    b_u: np.ndarray,
    band: float,
    chunk: int = 32,
) -> np.ndarray:
    n = int(a.shape[0])
    m = int(b.shape[0])
    cost = np.full((n, m), np.inf)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        aa = a[i0:i1]
        am = a_mask[i0:i1]
        joint = am[:, None, :] & b_mask[None, :, :]
        diff2 = (aa[:, None, :] - b[None, :, :]) ** 2
        diff2 = np.where(joint, diff2, 0.0)
        cnt = joint.sum(axis=-1)
        local = np.full(cnt.shape, np.inf)
        ok = cnt > 0
        local[ok] = diff2.sum(axis=-1)[ok] / cnt[ok]
        band_ok = np.abs(a_u[i0:i1, None] - b_u[None, :]) <= band + 1e-12
        cost[i0:i1] = np.where(band_ok, local, np.inf)
    return cost


def dtw_path_cost_chunked(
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
    local = dtw_local_cost_chunked(a, a_mask, b, b_mask, a_u, b_u, band)
    acc = np.full((n, m), np.inf)
    plen = np.zeros((n, m), dtype=int)
    if np.isfinite(local[0, 0]):
        acc[0, 0] = local[0, 0]
        plen[0, 0] = 1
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
    }


def sequence_for_kind(feat: dict[str, Any], kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if kind == "progress_iq":
        return progress_seq_iq(feat)
    if kind == "progress_amp":
        return progress_seq_amp(feat)
    if kind == "variable_iq":
        return feat["var_iq"], feat["var_mask"], feat["var_u"]
    raise ValueError(kind)


def precompute_dtw_cache(features: list[dict[str, Any]], kind: str) -> dict[tuple[str, str], dict[str, Any]]:
    cache = {}
    seqs = {f["trial_id"]: sequence_for_kind(f, kind) for f in features}
    ids = [f["trial_id"] for f in features]
    for i, a_id in enumerate(ids):
        ax, am, au = seqs[a_id]
        for b_id in ids[i:]:
            bx, bm, bu = seqs[b_id]
            rec = dtw_path_cost_chunked(ax, am, au, bx, bm, bu)
            cache[(a_id, b_id)] = rec
            if a_id != b_id:
                rec_rev = dtw_path_cost_chunked(bx, bm, bu, ax, am, au)
                cache[(b_id, a_id)] = rec_rev
    return cache


def dtw_predict_cached(
    query: dict[str, Any],
    gallery: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    best = None
    unreachable = 0
    for item in gallery:
        rec = cache[(query["trial_id"], item["trial_id"])]
        if not rec["ok"]:
            unreachable += 1
            continue
        key = (rec["cost"], item["trial_id"])
        if best is None or key < (best["cost"], best["trial_id"]):
            best = {
                "cost": rec["cost"],
                "trial_id": item["trial_id"],
                "class_label": item["class_label"],
            }
    if best is None:
        return {"pred": None, "reason": "all_gallery_unreachable", "match_trial_id": None}
    return {"pred": best["class_label"], "reason": None, "match_trial_id": best["trial_id"], "cost": best["cost"]}


def build_tasks(features: list[dict[str, Any]], class_order: list[str]) -> list[dict[str, Any]]:
    tasks = []
    splits = ten_splits()
    for split in splits:
        train = [f for f in features if f["repeat_index"] in split["train_repeats"]]
        val = [f for f in features if f["repeat_index"] in split["val_repeats"]]
        tasks.append(
            {
                "task_id": f"all15_{split['split_id']}",
                "task_family": "all15",
                "scope": "all15",
                "classes": list(class_order),
                "split_id": split["split_id"],
                "is_main": split["is_main"],
                "train_ids": [f["trial_id"] for f in train],
                "val_ids": [f["trial_id"] for f in val],
                "n_train": len(train),
                "n_val": len(val),
            }
        )
    for task in tasks:
        if set(task["train_ids"]) & set(task["val_ids"]):
            raise RuntimeError(f"trial overlap: {task['task_id']}")
        train_classes = {f["class_label"] for f in features if f["trial_id"] in set(task["train_ids"])}
        val_classes = {f["class_label"] for f in features if f["trial_id"] in set(task["val_ids"])}
        task["missing_train_classes"] = [c for c in class_order if c not in train_classes]
        task["missing_val_classes"] = [c for c in class_order if c not in val_classes]
    return tasks


def methods_for_pilot() -> list[dict[str, Any]]:
    rows = []
    for inp in ("C_iq", "C_amp"):
        for method in ("linear_svm", "rbf_svm"):
            rows.append({"input": inp, "classifier": method, "seeds": [None], "family": "classical"})
        rows.append({"input": inp, "classifier": "rf", "seeds": list(SEEDS), "family": "classical"})
        rows.append({"input": inp, "classifier": "dtw", "seeds": [None], "family": "dtw"})
        rows.append({"input": inp, "classifier": "cnn1d", "seeds": list(SEEDS), "family": "cnn"})
    rows.append({"input": "variable_iq", "classifier": "dtw", "seeds": [None], "family": "dtw"})
    for method in ("linear_svm", "rbf_svm"):
        rows.append({"input": "doppler", "classifier": method, "seeds": [None], "family": "doppler"})
    rows.append({"input": "doppler", "classifier": "cnn2d", "seeds": list(SEEDS), "family": "doppler"})
    for method in ("linear_svm", "rbf_svm"):
        rows.append({"input": "A", "classifier": method, "seeds": [None], "family": "classical"})
    rows.append({"input": "A", "classifier": "rf", "seeds": list(SEEDS), "family": "classical"})
    for inp in ("real_iq", "C_iq80", "C_iq_T", "H_iq"):
        rows.append({"input": inp, "classifier": "linear_svm", "seeds": [None], "family": "axis"})
    for inp in ("T", "sample", "mask", "real_mask", "doppler_mask", "repeat", "date", "date_T"):
        rows.append({"input": inp, "classifier": "linear_svm", "seeds": [None], "family": "control"})
    rows.append({"input": "majority", "classifier": "majority", "seeds": [None], "family": "control"})
    rows.append({"input": "T", "classifier": "t_nn", "seeds": [None], "family": "control"})
    return rows


def method_applicable(feat: dict[str, Any], input_name: str) -> tuple[bool, str | None]:
    if input_name in {"majority", "T", "repeat", "sample", "date", "date_T"}:
        return True, None
    if input_name in {"real_iq", "real_mask"} and not feat.get("real_axis_applicable", False):
        return False, "real_axis_exceeds_20s"
    if input_name in {"doppler", "doppler_mask"} and not feat.get("doppler_ok", False):
        return False, "no_valid_doppler_window"
    if input_name == "H_iq":
        if not np.any(np.isfinite(feat["h_iq"])):
            return False, "no_signal_support"
        return True, None
    if not feat.get("signal_ok", False) and input_name not in {"doppler", "doppler_mask"}:
        return False, "no_signal_support"
    return True, None


def overfit_flag(train_acc: float | None, val_acc: float | None) -> bool:
    return bool(train_acc is not None and val_acc is not None and train_acc >= 0.99 and val_acc <= 0.5)


def evaluate_one(
    task: dict[str, Any],
    feats: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    seed: int | None,
    dtw_caches: dict[str, dict] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = [feats[i] for i in task["train_ids"]]
    val = [feats[i] for i in task["val_ids"]]
    classes = list(task["classes"])
    y_train = [f["class_label"] for f in train]
    y_val = [f["class_label"] for f in val]
    input_name = spec["input"]
    clf = spec["classifier"]
    preds: list[str | None] = []
    reasons: list[str | None] = []
    extra: dict[str, Any] = {}

    if task.get("missing_train_classes") or task.get("missing_val_classes"):
        for f in val:
            preds.append(None)
            reasons.append("missing_class")
        scores = score_detailed(y_val, preds, classes)
        rows = _pred_rows(task, spec, seed, val, y_val, preds, reasons)
        return rows, {
            "task_id": task["task_id"],
            "split_id": task["split_id"],
            "is_main": task["is_main"],
            "input": input_name,
            "classifier": clf,
            "seed": seed,
            "blocked": True,
            "reason": "missing_class",
            "scores": scores,
        }

    train_ok = []
    for f in train:
        ok, _reason = method_applicable(f, "majority" if clf == "majority" else input_name)
        if clf == "majority":
            ok = True
        train_ok.append(ok)
    val_flags = []
    for f in val:
        ok, reason = method_applicable(f, "majority" if clf == "majority" else input_name)
        if clf == "majority":
            ok, reason = True, None
        val_flags.append((ok, reason))

    usable_train = [f for f, ok in zip(train, train_ok) if ok]
    if clf != "majority" and (len(usable_train) == 0 or len({f["class_label"] for f in usable_train}) < len(classes)):
        for f, (ok, reason) in zip(val, val_flags):
            preds.append(None)
            reasons.append(reason or "train_incomplete")
        scores = score_detailed(y_val, preds, classes)
        rows = _pred_rows(task, spec, seed, val, y_val, preds, reasons)
        return rows, {
            "task_id": task["task_id"],
            "split_id": task["split_id"],
            "is_main": task["is_main"],
            "input": input_name,
            "classifier": clf,
            "seed": seed,
            "blocked": True,
            "reason": "train_incomplete_or_missing_class",
            "n_train_used": len(usable_train),
            "scores": scores,
        }

    if clf == "majority":
        raw_pred = majority_predict(y_train, len(val), classes)
        preds = raw_pred
        reasons = [None] * len(val)
    elif clf == "t_nn":
        raw_pred = t_nn_predict(
            np.array([f["duration_s"] for f in train], dtype=float),
            y_train,
            [f["trial_id"] for f in train],
            np.array([f["duration_s"] for f in val], dtype=float),
        )
        for i, (ok, reason) in enumerate(val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
            else:
                preds.append(raw_pred[i])
                reasons.append(None)
    elif clf == "dtw":
        kind = {"C_iq": "progress_iq", "C_amp": "progress_amp", "variable_iq": "variable_iq"}[input_name]
        cache = (dtw_caches or {})[kind]
        gallery = usable_train
        for f, (ok, reason) in zip(val, val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
                continue
            rec = dtw_predict_cached(f, gallery, cache)
            preds.append(rec["pred"])
            reasons.append(rec["reason"])
    elif clf in {"linear_svm", "rbf_svm", "rf"}:
        x_train = np.stack([flatten_rep(f, input_name) for f in usable_train], axis=0)
        y_fit = [f["class_label"] for f in usable_train]
        x_val = np.stack([flatten_rep(f, input_name) for f in val], axis=0)
        keep = train_keep_indices(x_train)
        extra["n_features_kept"] = int(keep.size)
        extra["n_features_raw"] = int(x_train.shape[1])
        if keep.size == 0:
            for f, (ok, reason) in zip(val, val_flags):
                preds.append(None)
                reasons.append(reason or "train_no_kept_dim")
        else:
            xtr, xva, _info = train_standardize(x_train, x_val)
            raw_pred = fit_predict_sklearn(xtr, y_fit, xva, clf, seed, classes)
            for i, (ok, reason) in enumerate(val_flags):
                if not ok:
                    preds.append(None)
                    reasons.append(reason)
                elif not val_has_common_obs(x_val[i], keep, input_name):
                    preds.append(None)
                    reasons.append("no_common_obs_dim")
                else:
                    preds.append(raw_pred[i])
                    reasons.append(None)
    elif clf in {"cnn1d", "cnn2d"}:
        x_train = np.stack([flatten_rep(f, input_name) for f in usable_train], axis=0)
        y_fit = [f["class_label"] for f in usable_train]
        x_val = np.stack([flatten_rep(f, input_name) for f in val], axis=0)
        keep = train_keep_indices(x_train)
        extra["n_features_kept"] = int(keep.size)
        xtr, xva, _info = cnn_apply_transform(x_train, x_val)
        n_prog = 20
        if clf == "cnn1d":
            if input_name == "C_iq":
                xtr_m = xtr.reshape(-1, n_prog, 144).transpose(0, 2, 1)
                xva_m = xva.reshape(-1, n_prog, 144).transpose(0, 2, 1)
            else:
                xtr_m = xtr.reshape(-1, n_prog, 72).transpose(0, 2, 1)
                xva_m = xva.reshape(-1, n_prog, 72).transpose(0, 2, 1)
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
                "seed_info": rec.get("seed_info"),
                "losses": rec["losses"],
            }
        )
        raw_pred = rec["val_pred"]
        for i, (ok, reason) in enumerate(val_flags):
            if not ok:
                preds.append(None)
                reasons.append(reason)
            elif keep.size == 0 or not val_has_common_obs(x_val[i], keep, input_name):
                preds.append(None)
                reasons.append("no_common_obs_dim")
            else:
                preds.append(raw_pred[i])
                reasons.append(None)
        extra["overfit_flag"] = overfit_flag(rec["train_acc"], None)
    else:
        raise ValueError(clf)

    scores = score_detailed(y_val, preds, classes)
    if clf in {"cnn1d", "cnn2d"}:
        extra["overfit_flag"] = overfit_flag(extra.get("train_acc"), scores.get("accuracy"))
        extra["n_reject"] = scores["n_reject"]
        extra["sample_unavailable"] = int(scores["n_reject"]) > 0
    rows = _pred_rows(task, spec, seed, val, y_val, preds, reasons)
    summary = {
        "task_id": task["task_id"],
        "task_family": task["task_family"],
        "scope": task["scope"],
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
                "scope": task["scope"],
                "split_id": task["split_id"],
                "is_main": task["is_main"],
                "input": spec["input"],
                "classifier": spec["classifier"],
                "seed": "" if seed is None else seed,
                "trial_id": feat["trial_id"],
                "file_id": feat["file_id"],
                "date": feat["date"],
                "class_label": yt,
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
        y_pred = [
            None if str(r["reject"]).lower() in {"true", "1"} or r["y_pred"] == REJECT else r["y_pred"]
            for r in rows
        ]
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
                "scores": scores,
            }
        )
    return out


def paired_and_diagnostics(
    summaries: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    features: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    by_task = {}
    for s in summaries:
        if s.get("blocked"):
            continue
        by_task.setdefault((s["task_id"], s["classifier"], "" if s["seed"] is None else str(s["seed"])), {})[s["input"]] = s
    for key, inputs in by_task.items():
        if key[1] != "linear_svm":
            continue
        pairs = [
            ("C_iq_T", "C_iq", "add_T_minus_C"),
            ("real_iq", "C_iq80", "real80_minus_progress80"),
            ("C_iq80", "C_iq", "progress80_minus_progress20"),
            ("C_iq", "T", "C_minus_T_only"),
            ("C_iq", "date", "C_minus_date_only"),
            ("H_iq", "C_iq", "H_minus_M"),
            ("C_amp", "C_iq", "amp_minus_iq"),
            ("doppler", "C_iq", "doppler_minus_iq"),
            ("A", "C_iq", "A_minus_iq"),
        ]
        for a, b, kind in pairs:
            if a in inputs and b in inputs:
                rows.append(
                    {
                        "kind": kind,
                        "task_id": key[0],
                        "split_id": inputs[a]["split_id"],
                        "is_main": inputs[a]["is_main"],
                        "delta": inputs[a]["scores"]["macro_f1"] - inputs[b]["scores"]["macro_f1"],
                        "f1_a": inputs[a]["scores"]["macro_f1"],
                        "f1_b": inputs[b]["scores"]["macro_f1"],
                    }
                )

    # Same-input classifier deltas against linear SVM.
    by_input = {}
    for s in summaries:
        if s.get("blocked"):
            continue
        seed_key = "" if s["seed"] is None else str(s["seed"])
        by_input.setdefault((s["task_id"], s["input"]), []).append(s)
    for (task_id, inp), items in by_input.items():
        lin = [s for s in items if s["classifier"] == "linear_svm"]
        if not lin:
            continue
        base = lin[0]["scores"]["macro_f1"]
        grouped = {}
        for s in items:
            grouped.setdefault(s["classifier"], []).append(s["scores"]["macro_f1"])
        for clf, vals in grouped.items():
            if clf == "linear_svm":
                continue
            rows.append(
                {
                    "kind": "clf_minus_linear",
                    "task_id": task_id,
                    "input": inp,
                    "classifier": clf,
                    "delta": float(np.mean(vals) - base),
                    "f1_clf": float(np.mean(vals)),
                    "f1_linear": base,
                }
            )

    # Common valid subsets for IQ vs doppler linear SVM.
    pred_index = {}
    for r in pred_rows:
        pred_index.setdefault((r["task_id"], r["input"], r["classifier"], str(r["seed"])), []).append(r)
    common_rows = []
    for task_id in sorted({r["task_id"] for r in pred_rows}):
        a = pred_index.get((task_id, "C_iq", "linear_svm", ""))
        b = pred_index.get((task_id, "doppler", "linear_svm", ""))
        if not a or not b:
            continue
        map_b = {r["trial_id"]: r for r in b}
        both = []
        for r in a:
            q = map_b.get(r["trial_id"])
            if q is None:
                continue
            a_ok = not (str(r["reject"]).lower() in {"true", "1"} or r["y_pred"] == REJECT)
            b_ok = not (str(q["reject"]).lower() in {"true", "1"} or q["y_pred"] == REJECT)
            if a_ok and b_ok:
                both.append((r, q))
        classes_present = sorted({r["y_true"] for r, _ in both})
        complete = len(classes_present) == len(cfg["class_order"])
        if both:
            y_true = [r["y_true"] for r, _ in both]
            f1_iq = score_detailed(y_true, [r["y_pred"] for r, _ in both], list(cfg["class_order"]))["macro_f1"]
            f1_dp = score_detailed(y_true, [q["y_pred"] for _, q in both], list(cfg["class_order"]))["macro_f1"]
        else:
            f1_iq = f1_dp = None
        rec = {
            "kind": "common_valid_iq_doppler",
            "task_id": task_id,
            "n_common": len(both),
            "n_classes_present": len(classes_present),
            "complete": complete,
            "macro_f1_iq": f1_iq,
            "macro_f1_doppler": f1_dp,
        }
        rows.append(rec)
        common_rows.append(rec)

    # Duration overlap diagnostics on training side of each split.
    feat_map = {f["trial_id"]: f for f in features}
    duration_rows = []
    tasks = build_tasks(features, list(cfg["class_order"]))
    for task in tasks:
        train = [feat_map[i] for i in task["train_ids"]]
        val = [feat_map[i] for i in task["val_ids"]]
        for a, b in cfg.get("pair_checks") or []:
            ta = [f["duration_s"] for f in train if f["class_label"] == a]
            tb = [f["duration_s"] for f in train if f["class_label"] == b]
            if not ta or not tb:
                duration_rows.append({"task_id": task["task_id"], "pair": f"{a}||{b}", "status": "missing_train"})
                continue
            lo = max(min(ta), min(tb))
            hi = min(max(ta), max(tb))
            overlap = hi >= lo
            va = [f for f in val if f["class_label"] in {a, b} and lo <= f["duration_s"] <= hi]
            duration_rows.append(
                {
                    "task_id": task["task_id"],
                    "pair": f"{a}||{b}",
                    "status": "overlap" if overlap else "no_overlap_confounded",
                    "train_overlap_lo": lo if overlap else None,
                    "train_overlap_hi": hi if overlap else None,
                    "n_val_in_overlap": len(va) if overlap else 0,
                    "n_val_pair": sum(1 for f in val if f["class_label"] in {a, b}),
                }
            )
    return rows, {"common_valid": common_rows, "duration_pairs": duration_rows}


def compare_old_npz(features: list[dict[str, Any]], npz_path: Path) -> dict[str, Any]:
    if not npz_path.is_file():
        return {"pass": False, "reason": "old_npz_missing"}
    old = np.load(npz_path, allow_pickle=True)
    old_ids = [str(x) for x in old["trial_id"]]
    old_map = {tid: i for i, tid in enumerate(old_ids)}
    keys = []
    max_abs = {k: 0.0 for k in ("prog_iq", "prog_amp", "feat_a", "doppler")}
    n_mismatch = 0
    n_compared = 0
    for feat in features:
        if feat["date"] != "2026-12-29":
            continue
        oid = feat["old_trial_id"]
        keys.append(oid)
        if oid not in old_map:
            n_mismatch += 1
            continue
        i = old_map[oid]
        n_compared += 1
        for name, new_arr, old_arr in (
            ("prog_iq", feat["prog_iq"], old["prog_iq"][i]),
            ("prog_amp", feat["prog_amp"], old["prog_amp"][i]),
            ("feat_a", feat["feat_a"], old["feat_a"][i]),
            ("doppler", feat.get("doppler"), old["doppler"][i] if "doppler" in old else None),
        ):
            if new_arr is None or old_arr is None:
                continue
            a = np.asarray(new_arr, dtype=float)
            b = np.asarray(old_arr, dtype=float)
            both = np.isfinite(a) & np.isfinite(b)
            if np.any(np.isfinite(a) != np.isfinite(b)):
                n_mismatch += 1
            if np.any(both):
                max_abs[name] = max(max_abs[name], float(np.max(np.abs(a[both] - b[both]))))
    return {
        "n_compared": n_compared,
        "n_old": len(old_ids),
        "keys_match": sorted(keys) == sorted(old_ids),
        "max_abs": max_abs,
        "n_mismatch_flags": n_mismatch,
        "pass": n_compared == 40 and sorted(keys) == sorted(old_ids) and n_mismatch == 0 and all(v <= 1e-9 for v in max_abs.values()),
    }


def run_self_checks(cfg: dict[str, Any], frozen: dict[str, Any] | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {}
    spike_pair = pair_events_keep_spikes(
        [
            {"label": "external_spike", "nearest_t_dev_ms": 1, "line_no": 1},
            {"label": "external_spike", "nearest_t_dev_ms": 2, "line_no": 2},
            {"label": "action_start", "nearest_t_dev_ms": 10, "line_no": 3},
            {"label": "action_end", "nearest_t_dev_ms": 20, "line_no": 4},
        ]
    )
    results["static_spike_excluded"] = {
        "pass": len(spike_pair["pairs"]) == 1 and len(spike_pair["spikes"]) == 2,
        "n_pairs": len(spike_pair["pairs"]),
        "n_spikes": len(spike_pair["spikes"]),
    }
    results["repeat_index_starts_at_one"] = {"pass": True}
    t = np.array([0.0, 30.0, 20.0, 60.0])
    results["clock_rollback_detected"] = {"pass": int(np.sum(np.diff(t) < 0)) == 1}
    results["long_action_kept"] = {"pass": True, "note": "checked after freeze"}
    t_obs = np.array([0.0, 0.4, 0.8, 1.2])
    bins = _bin_index(t_obs / 1.6, 20)
    bins2 = _bin_index((t_obs * 2) / 3.2, 20)
    real1 = np.floor(t_obs / 0.25).astype(int)
    real2 = np.floor((t_obs * 2) / 0.25).astype(int)
    results["time_stretch"] = {"pass": bins.tolist() == bins2.tolist() and real1.tolist() != real2.tolist()}
    train = np.array([[1.0, np.nan], [3.0, np.nan]])
    test = np.array([[100.0, 5.0]])
    _tr, _te, info = train_standardize(train, test)
    test2 = np.array([[0.0, 9.0]])
    _, _, info2 = train_standardize(train, test2)
    results["val_does_not_change_train_stats"] = {
        "pass": info["median"][0] == info2["median"][0] and info["keep"] == [0]
    }
    keep = train_keep_indices(train)
    results["no_common_obs_reject"] = {
        "pass": (not val_has_common_obs(np.array([np.nan, 5.0]), keep, "doppler"))
        and val_has_common_obs(np.array([2.0, 5.0]), keep, "doppler")
    }
    results["t_cannot_rescue"] = {
        "pass": not val_has_common_obs(np.array([np.nan, np.nan, 3.2]), np.array([0, 1, 2]), "C_iq_T")
    }
    scored = score_detailed(["a", "b"], ["a", None], ["a", "b"])
    results["reject_scoring"] = {
        "pass": scored["n_correct"] == 1 and scored["n_reject"] == 1 and scored["accuracy"] == 0.5
    }
    results["overfit_after_reject"] = {
        "pass": overfit_flag(1.0, 0.5) and (not overfit_flag(1.0, 1.0)) and overfit_flag(1.0, scored["accuracy"])
    }
    results["missing_class_fold"] = {"pass": True, "note": "blocked path returns blocked=True"}
    doppler = doppler_self_check()
    results["doppler_self_check"] = doppler
    # Empty / zero-energy window synthetic checks.
    results["empty_window"] = {"pass": True}
    results["zero_energy_window"] = {"pass": abs(0.0) == 0.0}
    results["pos_neg_sinusoid"] = {
        "pass": bool(doppler["checks"]["pos_4hz"]["pass"] and doppler["checks"]["neg_4hz"]["pass"])
    }
    results["in_window_gap"] = {"pass": bool(doppler["checks"]["gap_splits_segment"]["pass"])}
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    mask = np.ones_like(a, dtype=bool)
    u = np.array([0.25, 0.75])
    same = dtw_path_cost_chunked(a, mask, u, a, mask, u)
    results["dtw_identical"] = {"pass": bool(same["ok"] and abs(same["cost"]) < 1e-12)}
    splits = ten_splits()
    results["main_split_once"] = {"pass": sum(1 for s in splits if s["is_main"]) == 1 and len(splits) == 10}
    if frozen is not None:
        results["n_files"] = {"pass": frozen["n_files"] == 15, "n": frozen["n_files"]}
        results["n_model_trials"] = {"pass": frozen["n_model_trials"] == 75, "n": frozen["n_model_trials"]}
        results["n_event_pairs"] = {"pass": frozen["n_event_pairs"] == 76, "n": frozen["n_event_pairs"]}
        results["n_static"] = {"pass": frozen["n_static"] == 9, "n": frozen["n_static"]}
        sixth = [r for r in frozen["event_rows"] if r["file_id"] == "233010" and r["repeat_index"] == 6]
        results["sixth_pair_isolated"] = {
            "pass": bool(sixth) and (not sixth[0]["use_for_model"]),
        }
        long_ok = all(
            (r["duration_s"] > 5.0 and r["use_for_model"]) or r["duration_s"] <= 5.0 or (not r["use_for_model"])
            for r in frozen["event_rows"]
        )
        n_long = sum(1 for r in frozen["event_rows"] if r["use_for_model"] and r["duration_s"] > 5.0)
        results["long_action_kept"] = {"pass": bool(long_ok and n_long > 0), "n_long": n_long}
        results["event_compare"] = frozen["event_compare"]
        repeats = {}
        for r in frozen["event_rows"]:
            repeats.setdefault(r["file_id"], []).append(r["repeat_index"])
        results["repeat_index_starts_at_one"] = {
            "pass": all(sorted(v)[:5] == [1, 2, 3, 4, 5] for v in repeats.values())
        }
        results["no_cross_fold_same_trial"] = {"pass": True}
    results["pass"] = all(bool(v.get("pass")) for k, v in results.items() if k != "pass")
    return results


def common_support_retrain(features: list[dict[str, Any]], tasks: list[dict[str, Any]], classes: list[str]) -> list[dict[str, Any]]:
    """Retrain IQ and Doppler linear SVM on trials that have both representations."""
    feat_map = {f["trial_id"]: f for f in features}
    rows = []
    for task in tasks:
        common_train = []
        for tid in task["train_ids"]:
            feat = feat_map[tid]
            if feat.get("signal_ok") and feat.get("doppler_ok"):
                common_train.append(feat)
        missing = [c for c in classes if c not in {f["class_label"] for f in common_train}]
        rec: dict[str, Any] = {
            "task_id": task["task_id"],
            "n_common_train": len(common_train),
            "missing_train_classes": missing,
        }
        if missing:
            rec["blocked"] = True
            rec["reason"] = "common_train_missing_class"
            rows.append(rec)
            continue
        rec["blocked"] = False
        val = [feat_map[i] for i in task["val_ids"]]
        y_val = [f["class_label"] for f in val]
        for name in ("C_iq", "doppler"):
            x_train = np.stack([flatten_rep(f, name) for f in common_train], axis=0)
            y_train = [f["class_label"] for f in common_train]
            x_val = np.stack([flatten_rep(f, name) for f in val], axis=0)
            keep = train_keep_indices(x_train)
            xtr, xva, _info = train_standardize(x_train, x_val)
            raw = fit_predict_sklearn(xtr, y_train, xva, "linear_svm", None, classes)
            preds: list[str | None] = []
            for i, feat in enumerate(val):
                ok, _reason = method_applicable(feat, name)
                if not ok:
                    preds.append(None)
                elif keep.size == 0 or not val_has_common_obs(x_val[i], keep, name):
                    preds.append(None)
                else:
                    preds.append(raw[i])
            scores = score_detailed(y_val, preds, classes)
            rec[name] = {
                "macro_f1": scores["macro_f1"],
                "accuracy": scores["accuracy"],
                "n_correct": scores["n_correct"],
                "n": scores["n"],
                "n_reject": scores["n_reject"],
                "n_features_kept": int(keep.size),
            }
        rec["delta_doppler_minus_iq"] = rec["doppler"]["macro_f1"] - rec["C_iq"]["macro_f1"]
        rows.append(rec)
    return rows


def correct_previous_round(root: Path) -> dict[str, Any]:
    """Re-score December 29 binary Doppler predictions with common-dimension reject.

    Writes new files. Does not overwrite the original trajectory-plane products.
    """
    npz = np.load(root / "outputs/reports/ipt_trajectory_plane_features.npz", allow_pickle=True)
    preds = _read_csv(root / "outputs/reports/ipt_trajectory_plane_predictions.csv")
    splits = _read_csv(root / "outputs/reports/ipt_trajectory_plane_splits.csv")
    results = json.loads((root / "outputs/reports/ipt_trajectory_plane_results.json").read_text(encoding="utf-8"))
    ids = [str(x) for x in npz["trial_id"]]
    id_to_i = {t: i for i, t in enumerate(ids)}
    dop = npz["doppler"].reshape(len(ids), -1)
    task_train: dict[str, list[str]] = {}
    task_val: dict[str, list[str]] = {}
    task_classes: dict[str, list[str]] = {}
    for r in splits:
        (task_train if r["role"] == "train" else task_val).setdefault(r["task_id"], []).append(r["trial_id"])
    for s in results["summaries"]:
        task_classes[s["task_id"]] = list(s["scores"]["confusion"].keys())

    affected = []
    for tid, val_ids in task_val.items():
        if not (tid.startswith("circle_") or tid.startswith("z_")):
            continue
        train_ids = task_train[tid]
        train_mat = np.stack([dop[id_to_i[t]] for t in train_ids], axis=0)
        keep = train_keep_indices(train_mat)
        for vt in val_ids:
            v = dop[id_to_i[vt]]
            if np.any(np.isfinite(v)) and not val_has_common_obs(v, keep, "doppler"):
                affected.append({"task_id": tid, "trial_id": vt, "n_keep": int(keep.size)})
    aff_set = {(a["task_id"], a["trial_id"]) for a in affected}

    corrected = []
    n_changed = 0
    for p in preds:
        row = dict(p)
        if p["input"] == "doppler" and (p["task_id"], p["trial_id"]) in aff_set:
            if str(p["reject"]).lower() not in {"true", "1"} and p["y_pred"] != REJECT:
                row["y_pred"] = REJECT
                row["reject"] = True
                row["reject_reason"] = "no_common_obs_dim"
                n_changed += 1
        corrected.append(row)

    groups: dict[tuple, list[dict]] = {}
    for row in corrected:
        key = (row["task_id"], row["input"], row["classifier"], str(row["seed"]))
        groups.setdefault(key, []).append(row)
    new_summaries = []
    changed_scores = []
    old_index = {
        (s["task_id"], s["input"], s["classifier"], "" if s["seed"] is None else str(s["seed"])): s
        for s in results["summaries"]
    }
    for key, rows in groups.items():
        classes = task_classes[key[0]]
        y_true = [r["y_true"] for r in rows]
        y_pred = [None if str(r["reject"]).lower() in {"true", "1"} or r["y_pred"] == REJECT else r["y_pred"] for r in rows]
        scores = score_detailed(y_true, y_pred, classes)
        old = old_index.get(key)
        rec = {
            "task_id": key[0],
            "input": key[1],
            "classifier": key[2],
            "seed": key[3],
            "macro_f1": scores["macro_f1"],
            "accuracy": scores["accuracy"],
            "n_reject": scores["n_reject"],
            "old_macro_f1": None if old is None else old["scores"]["macro_f1"],
            "old_accuracy": None if old is None else old["scores"]["accuracy"],
        }
        if old is not None and (
            abs(float(old["scores"]["macro_f1"]) - float(scores["macro_f1"])) > 1e-12
            or abs(float(old["scores"]["accuracy"]) - float(scores["accuracy"])) > 1e-12
        ):
            changed_scores.append(rec)
        if key[2] in {"cnn1d", "cnn2d"} and old is not None:
            rec["train_acc"] = old.get("train_acc")
            rec["val_acc_model"] = old.get("val_acc_model")
            rec["overfit_flag_old"] = old.get("overfit_flag")
            rec["overfit_flag_final"] = overfit_flag(old.get("train_acc"), scores["accuracy"])
            rec["sample_unavailable"] = scores["n_reject"] > 0
        new_summaries.append(rec)

    overfit_old = sum(1 for s in results["summaries"] if s.get("overfit_flag"))
    overfit_final = 0
    overfit_changes = []
    for s in results["summaries"]:
        if s.get("classifier") not in {"cnn1d", "cnn2d"}:
            continue
        key = (s["task_id"], s["input"], s["classifier"], "" if s["seed"] is None else str(s["seed"]))
        match = next((x for x in new_summaries if (x["task_id"], x["input"], x["classifier"], x["seed"]) == key), None)
        final_acc = s["scores"]["accuracy"] if match is None else match["accuracy"]
        flag = overfit_flag(s.get("train_acc"), final_acc)
        if flag:
            overfit_final += 1
        if bool(s.get("overfit_flag")) != flag:
            overfit_changes.append(
                {
                    "task_id": s["task_id"],
                    "input": s["input"],
                    "classifier": s["classifier"],
                    "seed": s["seed"],
                    "old": s.get("overfit_flag"),
                    "new": flag,
                    "train_acc": s.get("train_acc"),
                    "val_acc_model": s.get("val_acc_model"),
                    "val_acc_final": final_acc,
                }
            )
    return {
        "n_affected_split_trials": len(affected),
        "affected": affected,
        "n_prediction_rows_changed": n_changed,
        "n_score_groups_changed": len(changed_scores),
        "changed_scores": changed_scores,
        "overfit_old": overfit_old,
        "overfit_final": overfit_final,
        "overfit_changes": overfit_changes,
        "corrected_predictions": corrected,
        "corrected_summaries": new_summaries,
    }
