"""Shared IPT batch loading, event pairing and trial indexing.

Raw JSONL logs stay read-only. Device timestamps, original I/Q and the
per-tone validity mask are preserved. Slow-time interpolation is not applied.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

N_GRID = 75
STRUCTURAL_GAP = {21, 22, 23}
KNOWN_LABELS = {"action_start", "action_end", "external_spike"}
DEFAULT_CONFIG = Path("config/scenarios/ipt_amp_phase_20261223.json")
EVENTS_CSV_NAME = "ipt_20261223_events.csv"


def project_root_from(start: Path | None = None) -> Path:
    start = Path.cwd().resolve() if start is None else Path(start).resolve()
    for path in [start, *start.parents]:
        if (path / "src").is_dir() and (path / "docs").is_dir():
            return path
    raise FileNotFoundError("cannot locate project root")


def load_batch_config(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    if "files" not in cfg or "data_dir" not in cfg:
        raise ValueError(f"invalid batch config: {path}")
    return cfg


def load_ipt_raw(path: Path) -> dict[str, Any]:
    """Load IPT frames without interpolation.

    Returns device timestamps in milliseconds, relative seconds from the first
    frame, complex H on the 0..74 grid, a boolean validity mask, sequence
    numbers, events and file metadata.
    """
    frames: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    end_rec: dict[str, Any] | None = None
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("record_type")
            if kind == "frame":
                frames.append(rec)
            elif kind == "event":
                events.append(rec)
            elif kind == "meta":
                meta = rec
            elif kind == "end":
                end_rec = rec
    if not frames:
        raise RuntimeError(f"no frames in {path}")

    n = len(frames)
    t_dev_ms = np.asarray([float(fr["t_dev_ms"]) for fr in frames], dtype=np.float64)
    seq = np.asarray([int(fr.get("seq", -1)) for fr in frames], dtype=np.int64)
    h = np.full((N_GRID, n), np.nan + 1j * np.nan, dtype=np.complex128)
    valid = np.zeros((N_GRID, n), dtype=bool)
    n_valid = np.zeros(n, dtype=np.int32)
    extra_keys: set[int] = set()
    for j, fr in enumerate(frames):
        channels = fr.get("channels") or {}
        count = 0
        for key, ch in channels.items():
            k = int(key)
            if k < 0 or k >= N_GRID:
                extra_keys.add(k)
                continue
            i_val = float(ch["I"])
            q_val = float(ch["Q"])
            h[k, j] = complex(i_val, q_val)
            valid[k, j] = True
            count += 1
        n_valid[j] = count

    t0 = float(t_dev_ms[0])
    t_s = (t_dev_ms - t0) / 1000.0
    return {
        "path": str(path),
        "meta": meta,
        "end": end_rec,
        "t_dev_ms": t_dev_ms,
        "t_s": t_s,
        "t0_dev_ms": t0,
        "seq": seq,
        "h": h,
        "valid": valid,
        "n_valid": n_valid,
        "events": events,
        "extra_channel_keys": sorted(extra_keys),
        "frame_type": meta.get("frame_type") or (frames[0].get("frame_type") if frames else None),
    }


def parse_action_pairs(events: list[dict[str, Any]]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Pair action_start with the next action_end. Keep original event records."""
    ordered = sorted(events, key=lambda ev: float(ev["nearest_t_dev_ms"]))
    pairs: list[dict] = []
    spikes: list[dict] = []
    discarded: list[dict] = []
    unknown: list[dict] = []
    pending = None
    pending_idx = None
    for idx, ev in enumerate(ordered):
        label = ev.get("label")
        t_ms = float(ev["nearest_t_dev_ms"])
        if label not in KNOWN_LABELS:
            unknown.append({"label": label, "t_ms": t_ms, "event_index": idx})
            continue
        if label == "external_spike":
            if pending is not None:
                discarded.append(
                    {
                        "reason": "start_without_end_before_spike",
                        "start_ms": pending,
                        "event_index": pending_idx,
                    }
                )
                pending = None
                pending_idx = None
            spikes.append(
                {
                    "t_ms": t_ms,
                    "nearest_seq": ev.get("nearest_seq"),
                    "event_index": idx,
                    "raw": ev,
                }
            )
            continue
        if label == "action_start":
            if pending is not None:
                discarded.append(
                    {
                        "reason": "consecutive_start",
                        "start_ms": pending,
                        "event_index": pending_idx,
                    }
                )
            pending = t_ms
            pending_idx = idx
            continue
        if pending is None:
            discarded.append({"reason": "orphan_end", "end_ms": t_ms, "event_index": idx})
        else:
            pairs.append(
                {
                    "start_ms": pending,
                    "end_ms": t_ms,
                    "start_event_index": pending_idx,
                    "end_event_index": idx,
                    "start_seq": ordered[pending_idx].get("nearest_seq") if pending_idx is not None else None,
                    "end_seq": ev.get("nearest_seq"),
                }
            )
            pending = None
            pending_idx = None
    if pending is not None:
        discarded.append({"reason": "trailing_start", "start_ms": pending, "event_index": pending_idx})
    return pairs, spikes, discarded, unknown


def pair_static_intervals(spikes: list[dict], first_action_ms: float | None) -> tuple[list[dict], list[dict]]:
    """Pair pre-action spikes two-by-two into static intervals."""
    anomalies: list[dict] = []
    pre = []
    post = []
    for sp in spikes:
        if first_action_ms is None or sp["t_ms"] < first_action_ms:
            pre.append(sp)
        else:
            post.append(sp)
    if post:
        anomalies.append(
            {
                "reason": "spike_after_first_action",
                "n": len(post),
                "times_ms": [sp["t_ms"] for sp in post],
            }
        )
    if len(pre) % 2 != 0:
        anomalies.append({"reason": "odd_pre_action_spikes", "n": len(pre)})
    intervals = []
    for i in range(0, len(pre) - 1, 2):
        a = pre[i]
        b = pre[i + 1]
        if b["t_ms"] <= a["t_ms"]:
            anomalies.append({"reason": "nonpositive_static_duration", "index": i // 2})
            continue
        intervals.append(
            {
                "static_index": i // 2,
                "start_ms": a["t_ms"],
                "end_ms": b["t_ms"],
                "start_seq": a.get("nearest_seq"),
                "end_seq": b.get("nearest_seq"),
                "start_event_index": a.get("event_index"),
                "end_event_index": b.get("event_index"),
            }
        )
    return intervals, anomalies


def nearest_frame_index(t_dev_ms: np.ndarray, t_query_ms: float) -> int:
    idx = int(np.argmin(np.abs(t_dev_ms - t_query_ms)))
    return idx


def frame_interval_stats(t_dev_ms: np.ndarray) -> dict[str, Any]:
    dt = np.diff(t_dev_ms)
    pos = dt[dt > 0]
    if pos.size == 0:
        return {
            "n_frames": int(t_dev_ms.size),
            "duration_s": 0.0,
            "fps_file": None,
            "dt_median_ms": None,
            "dt_p95_ms": None,
            "dt_min_ms": None,
            "dt_max_ms": None,
            "n_nonpositive_dt": int(np.sum(dt <= 0)),
            "n_gap_gt_1p5_median": 0,
        }
    med = float(np.median(pos))
    duration_s = float((t_dev_ms[-1] - t_dev_ms[0]) / 1000.0)
    fps = float((t_dev_ms.size - 1) / duration_s) if duration_s > 0 else None
    return {
        "n_frames": int(t_dev_ms.size),
        "duration_s": duration_s,
        "fps_file": fps,
        "dt_median_ms": med,
        "dt_p95_ms": float(np.percentile(pos, 95)),
        "dt_min_ms": float(pos.min()),
        "dt_max_ms": float(pos.max()),
        "n_nonpositive_dt": int(np.sum(dt <= 0)),
        "n_duplicate_or_reverse": int(np.sum(dt <= 0)),
        "n_gap_gt_1p5_median": int(np.sum(pos > 1.5 * med)),
        "clock_wrap_suspected": bool(np.any(dt < -1000.0)),
    }


def tone_revisit_stats(t_dev_ms: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    medians = []
    p95s = []
    coverages = []
    per_tone = []
    n = valid.shape[1]
    for k in range(N_GRID):
        if k in STRUCTURAL_GAP:
            per_tone.append(
                {
                    "tone": k,
                    "structural_gap": True,
                    "coverage": 0.0,
                    "revisit_median_ms": None,
                    "revisit_p95_ms": None,
                    "n_valid": 0,
                }
            )
            continue
        mask = valid[k]
        n_valid = int(mask.sum())
        coverage = float(n_valid / n) if n else 0.0
        coverages.append(coverage)
        times = t_dev_ms[mask]
        if times.size >= 2:
            d = np.diff(times)
            d = d[d > 0]
            med = float(np.median(d)) if d.size else None
            p95 = float(np.percentile(d, 95)) if d.size else None
        else:
            med = None
            p95 = None
        if med is not None:
            medians.append(med)
        if p95 is not None:
            p95s.append(p95)
        per_tone.append(
            {
                "tone": k,
                "structural_gap": False,
                "coverage": coverage,
                "revisit_median_ms": med,
                "revisit_p95_ms": p95,
                "n_valid": n_valid,
            }
        )
    return {
        "coverage_median": float(np.median(coverages)) if coverages else None,
        "coverage_min": float(np.min(coverages)) if coverages else None,
        "revisit_median_ms": float(np.median(medians)) if medians else None,
        "revisit_p95_ms": float(np.median(p95s)) if p95s else None,
        "per_tone": per_tone,
        "note": "per-tone device timestamps unavailable; frame t_dev_ms used as approximation",
    }


def slice_mask(t_dev_ms: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    """Left-closed, right-open window on device time."""
    return (t_dev_ms >= start_ms) & (t_dev_ms < end_ms)


def detect_reset_frames(h: np.ndarray, valid: np.ndarray, t_dev_ms: np.ndarray) -> np.ndarray:
    """Flag frames with a simultaneous multi-tone jump, used only as a quality mark."""
    n = h.shape[1]
    flags = np.zeros(n, dtype=bool)
    if n < 2:
        return flags
    both = valid[:, 1:] & valid[:, :-1]
    q = h[:, 1:] * np.conj(h[:, :-1])
    dphi = np.angle(q)
    jump = both & np.isfinite(dphi) & (np.abs(dphi) >= 0.9 * np.pi)
    n_both = both.sum(axis=0)
    n_jump = jump.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_both > 0, n_jump / np.maximum(n_both, 1), 0.0)
    flags[1:] = (n_both >= 8) & (frac >= 0.5)
    dt = np.diff(t_dev_ms)
    flags[1:] |= dt <= 0
    return flags


def audit_file(file_spec: dict[str, Any], data_dir: Path, batch: str) -> dict[str, Any]:
    path = Path(data_dir) / file_spec["file"]
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = load_ipt_raw(path)
    expected_type = file_spec.get("frame_type")
    anomalies: list[dict[str, Any]] = []
    if raw["frame_type"] != "ipt_combined_iq":
        anomalies.append({"reason": "unexpected_frame_type", "value": raw["frame_type"]})
    if expected_type and raw["frame_type"] != expected_type:
        anomalies.append({"reason": "frame_type_mismatch_config", "value": raw["frame_type"]})

    pairs, spikes, discarded, unknown = parse_action_pairs(raw["events"])
    first_action_ms = pairs[0]["start_ms"] if pairs else None
    statics, static_anom = pair_static_intervals(spikes, first_action_ms)
    anomalies.extend(discarded)
    anomalies.extend(unknown)
    anomalies.extend(static_anom)

    roles = list(file_spec.get("static_roles") or [])
    if len(statics) != len(roles):
        anomalies.append(
            {
                "reason": "static_count_mismatch",
                "parsed": len(statics),
                "expected_roles": len(roles),
            }
        )
    for i, st in enumerate(statics):
        st["role"] = roles[i] if i < len(roles) else "[待确认]"
        st["duration_s"] = (st["end_ms"] - st["start_ms"]) / 1000.0
        mask = slice_mask(raw["t_dev_ms"], st["start_ms"], st["end_ms"])
        st["n_frames"] = int(mask.sum())
        st["start_boundary_ms"] = float(
            raw["t_dev_ms"][nearest_frame_index(raw["t_dev_ms"], st["start_ms"])] - st["start_ms"]
        )
        st["end_boundary_ms"] = float(
            raw["t_dev_ms"][nearest_frame_index(raw["t_dev_ms"], st["end_ms"])] - st["end_ms"]
        )

    expected_trials = int(file_spec.get("expected_trials", 5))
    if len(pairs) != expected_trials:
        anomalies.append(
            {
                "reason": "trial_count_mismatch",
                "parsed": len(pairs),
                "expected": expected_trials,
            }
        )

    reset_flags = detect_reset_frames(raw["h"], raw["valid"], raw["t_dev_ms"])
    interval = frame_interval_stats(raw["t_dev_ms"])
    revisit = tone_revisit_stats(raw["t_dev_ms"], raw["valid"])
    suffix = Path(file_spec["file"]).stem.split("_")[-1]

    trials = []
    prev_end = statics[-1]["end_ms"] if statics else raw["t0_dev_ms"]
    for i, pair in enumerate(pairs):
        start_ms = float(pair["start_ms"])
        end_ms = float(pair["end_ms"])
        duration_s = (end_ms - start_ms) / 1000.0
        reasons = []
        if end_ms <= start_ms:
            reasons.append("nonpositive_duration")
        mask = slice_mask(raw["t_dev_ms"], start_ms, end_ms)
        n_frames = int(mask.sum())
        if n_frames < 3:
            reasons.append("too_few_frames")
        start_idx = nearest_frame_index(raw["t_dev_ms"], start_ms)
        end_idx = nearest_frame_index(raw["t_dev_ms"], end_ms)
        pre_mask = slice_mask(raw["t_dev_ms"], start_ms - 500.0, start_ms)
        gap_before_s = (start_ms - prev_end) / 1000.0
        trial_reset = bool(np.any(reset_flags[mask])) if n_frames else False
        if trial_reset:
            reasons.append("suspected_reset_inside_trial")
        trial_id = f"{batch}_{suffix}_t{i + 1:02d}"
        trials.append(
            {
                "trial_id": trial_id,
                "file": file_spec["file"],
                "file_suffix": suffix,
                "stage": file_spec.get("stage"),
                "task": file_spec.get("task"),
                "gesture": file_spec.get("gesture"),
                "repeat_index": i + 1,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_s": duration_s,
                "start_seq": pair.get("start_seq"),
                "end_seq": pair.get("end_seq"),
                "start_event_index": pair.get("start_event_index"),
                "end_event_index": pair.get("end_event_index"),
                "n_frames": n_frames,
                "start_boundary_ms": float(raw["t_dev_ms"][start_idx] - start_ms),
                "end_boundary_ms": float(raw["t_dev_ms"][end_idx] - end_ms),
                "gap_before_s": gap_before_s,
                "n_frames_pre_0p5s": int(pre_mask.sum()),
                "pre_0p5s_confirmed_rest": False,
                "pre_0p5s_note": "动作间含复位，空隙本身不能判为静止；逐次 Z 缺独立确认",
                "suspected_reset": trial_reset,
                "anomaly_reasons": reasons,
            }
        )
        prev_end = end_ms

    z_file_role = None
    z_file_static = None
    for st in statics:
        if st["role"] in {"已抬手", "拉的起始推位"}:
            z_file_role = st["role"]
            z_file_static = st
            break
    if z_file_static is None and statics:
        z_file_static = statics[-1]
        z_file_role = statics[-1]["role"]

    return {
        "file_spec": file_spec,
        "path": str(path),
        "raw": raw,
        "pairs": pairs,
        "spikes": spikes,
        "statics": statics,
        "trials": trials,
        "anomalies": anomalies,
        "interval": interval,
        "revisit": revisit,
        "reset_flags": reset_flags,
        "n_reset_frames": int(reset_flags.sum()),
        "z_file_role": z_file_role,
        "z_file_static": z_file_static,
        "n_spikes": len(spikes),
    }


def build_batch_index(config_path: Path, project_root: Path | None = None) -> dict[str, Any]:
    root = project_root_from() if project_root is None else Path(project_root)
    cfg = load_batch_config(config_path)
    data_dir = Path(cfg["data_dir"])
    batch = cfg.get("batch", "ipt_20261223")
    files = []
    all_trials = []
    all_statics = []
    all_anomalies = []
    for spec in cfg["files"]:
        spec = dict(spec)
        spec.setdefault("frame_type", cfg.get("frame_type"))
        audited = audit_file(spec, data_dir, batch)
        files.append(audited)
        for st in audited["statics"]:
            row = dict(st)
            row.update(
                {
                    "file": spec["file"],
                    "gesture": spec.get("gesture"),
                    "task": spec.get("task"),
                    "stage": spec.get("stage"),
                    "record_kind": "static",
                }
            )
            all_statics.append(row)
        for tr in audited["trials"]:
            all_trials.append(tr)
        for an in audited["anomalies"]:
            row = dict(an)
            row.update({"file": spec["file"], "record_kind": "anomaly"})
            all_anomalies.append(row)

    n_trials = len(all_trials)
    n_statics = len(all_statics)
    n_spikes = sum(f["n_spikes"] for f in files)
    summary = {
        "batch": batch,
        "n_files": len(files),
        "n_trials": n_trials,
        "n_static_intervals": n_statics,
        "n_spikes": n_spikes,
        "expected_trials": 35,
        "expected_static_intervals": 9,
        "expected_spikes": 18,
        "trial_count_ok": n_trials == 35,
        "static_count_ok": n_statics == 9,
        "spike_count_ok": n_spikes == 18,
        "n_anomalies": len(all_anomalies),
        "gestures": [f["file_spec"]["gesture"] for f in files],
    }
    return {
        "config": cfg,
        "config_path": str(config_path),
        "project_root": str(root),
        "files": files,
        "trials": all_trials,
        "statics": all_statics,
        "anomalies": all_anomalies,
        "summary": summary,
    }


def write_events_csv(index: dict[str, Any], out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_kind",
        "batch",
        "file",
        "stage",
        "task",
        "gesture",
        "trial_id",
        "repeat_index",
        "static_index",
        "static_role",
        "start_ms",
        "end_ms",
        "duration_s",
        "start_seq",
        "end_seq",
        "n_frames",
        "start_boundary_ms",
        "end_boundary_ms",
        "gap_before_s",
        "n_frames_pre_0p5s",
        "pre_0p5s_confirmed_rest",
        "suspected_reset",
        "anomaly_reason",
        "notes",
    ]
    batch = index["summary"]["batch"]
    rows: list[dict[str, Any]] = []
    for st in index["statics"]:
        rows.append(
            {
                "record_kind": "static",
                "batch": batch,
                "file": st["file"],
                "stage": st.get("stage"),
                "task": st.get("task"),
                "gesture": st.get("gesture"),
                "trial_id": "",
                "repeat_index": "",
                "static_index": st.get("static_index"),
                "static_role": st.get("role"),
                "start_ms": st.get("start_ms"),
                "end_ms": st.get("end_ms"),
                "duration_s": st.get("duration_s"),
                "start_seq": st.get("start_seq"),
                "end_seq": st.get("end_seq"),
                "n_frames": st.get("n_frames"),
                "start_boundary_ms": st.get("start_boundary_ms"),
                "end_boundary_ms": st.get("end_boundary_ms"),
                "gap_before_s": "",
                "n_frames_pre_0p5s": "",
                "pre_0p5s_confirmed_rest": "",
                "suspected_reset": "",
                "anomaly_reason": "",
                "notes": "文件前部静态段，不是动作",
            }
        )
    for tr in index["trials"]:
        rows.append(
            {
                "record_kind": "trial",
                "batch": batch,
                "file": tr["file"],
                "stage": tr.get("stage"),
                "task": tr.get("task"),
                "gesture": tr.get("gesture"),
                "trial_id": tr["trial_id"],
                "repeat_index": tr["repeat_index"],
                "static_index": "",
                "static_role": "",
                "start_ms": tr["start_ms"],
                "end_ms": tr["end_ms"],
                "duration_s": tr["duration_s"],
                "start_seq": tr.get("start_seq"),
                "end_seq": tr.get("end_seq"),
                "n_frames": tr.get("n_frames"),
                "start_boundary_ms": tr.get("start_boundary_ms"),
                "end_boundary_ms": tr.get("end_boundary_ms"),
                "gap_before_s": tr.get("gap_before_s"),
                "n_frames_pre_0p5s": tr.get("n_frames_pre_0p5s"),
                "pre_0p5s_confirmed_rest": tr.get("pre_0p5s_confirmed_rest"),
                "suspected_reset": tr.get("suspected_reset"),
                "anomaly_reason": ";".join(tr.get("anomaly_reasons") or []),
                "notes": tr.get("pre_0p5s_note"),
            }
        )
    for an in index["anomalies"]:
        rows.append(
            {
                "record_kind": "anomaly",
                "batch": batch,
                "file": an.get("file"),
                "stage": "",
                "task": "",
                "gesture": "",
                "trial_id": "",
                "repeat_index": "",
                "static_index": "",
                "static_role": "",
                "start_ms": an.get("start_ms", an.get("t_ms", "")),
                "end_ms": an.get("end_ms", ""),
                "duration_s": "",
                "start_seq": "",
                "end_seq": "",
                "n_frames": "",
                "start_boundary_ms": "",
                "end_boundary_ms": "",
                "gap_before_s": "",
                "n_frames_pre_0p5s": "",
                "pre_0p5s_confirmed_rest": "",
                "suspected_reset": "",
                "anomaly_reason": an.get("reason"),
                "notes": json.dumps({k: v for k, v in an.items() if k not in {"file", "record_kind", "reason"}}, ensure_ascii=False),
            }
        )
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
