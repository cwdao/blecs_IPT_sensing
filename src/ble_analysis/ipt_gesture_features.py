"""Mixed-session IPT gesture indexing, coverage audit and classification guards.

Cue tables are prompts, not ground truth. File-level gesture labels from the
December batches cannot be copied onto mixed eleven-class sessions.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from ble_analysis.ipt_batch import (
    STRUCTURAL_GAP,
    build_batch_index,
    parse_action_pairs,
)
from ble_analysis.ipt_diagnostic_correction import (
    continuous_segments,
    strict_pair_table,
    tone_stft_features,
    trial_median_dt_ms,
)

GESTURES_11 = (
    "推",
    "拉",
    "左到右",
    "右到左",
    "往返",
    "停顿往返",
    "双往返",
    "顺时针圈",
    "逆时针圈",
    "正写Z",
    "回描Z",
)
USABLE_TONES = tuple(k for k in range(75) if k not in STRUCTURAL_GAP)


def load_cues(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def cues_are_unconfirmed(rows: list[dict[str, str]]) -> bool:
    if not rows:
        return True
    return all(not (row.get("actual_gesture") or "").strip() for row in rows)


def pair_events_with_confirmation(
    events: list[dict[str, Any]],
    confirmations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match action pairs to independent confirmations by event anchors.

    A missing confirmation isolates that pair. Later labels are not shifted.
    Cue order is never treated as truth.
    """
    pairs, _spikes, discarded, unknown = parse_action_pairs(events)
    unused = list(confirmations)
    trials = []
    for i, pair in enumerate(pairs):
        match = None
        for j, conf in enumerate(unused):
            by_index = conf.get("start_event_index") == pair["start_event_index"]
            by_time = conf.get("start_ms") is not None and float(conf["start_ms"]) == float(pair["start_ms"])
            if by_index or by_time:
                match = unused.pop(j)
                break
        actual = (match or {}).get("actual_gesture")
        confirmed = bool(actual)
        trials.append(
            {
                "pair_index": i,
                "start_ms": pair["start_ms"],
                "end_ms": pair["end_ms"],
                "start_event_index": pair["start_event_index"],
                "end_event_index": pair["end_event_index"],
                "actual_gesture": actual if confirmed else None,
                "label_status": "confirmed" if confirmed else "unconfirmed",
                "cue_id": (match or {}).get("cue_id"),
                "quality": (match or {}).get("quality"),
                "planned_gesture": (match or {}).get("planned_gesture"),
            }
        )
    return {
        "trials": trials,
        "discarded": discarded,
        "unknown_events": unknown,
        "unmatched_confirmations": unused,
    }


def make_trial_id(session: str, file_stem: str, pair_index: int) -> str:
    return f"{session}_{file_stem}_t{pair_index + 1:03d}"


def assign_folds(trials: list[dict[str, Any]], scheme: str) -> list[dict[str, Any]]:
    """Leave-day or leave-session folds. Same mother trial never crosses folds."""
    out = []
    for trial in trials:
        row = dict(trial)
        day = trial.get("date")
        session = trial.get("session")
        if scheme == "leave_day":
            row["fold"] = f"test_{day}"
        elif scheme == "leave_session":
            row["fold"] = f"test_{session}"
        else:
            raise ValueError(scheme)
        out.append(row)
    return out


def mother_ids_cross_folds(rows: list[dict[str, Any]]) -> bool:
    seen: dict[str, str] = {}
    for row in rows:
        mother = str(row.get("mother_id") or row.get("trial_id"))
        fold = str(row.get("fold"))
        if mother in seen and seen[mother] != fold:
            return True
        seen[mother] = fold
    return False


def sessions_are_independent(rows: list[dict[str, Any]]) -> bool:
    """Restarted sessions must keep separate trial keys even if clocks look similar."""
    keys = [(row.get("session"), row.get("trial_id")) for row in rows]
    return len(keys) == len(set(keys)) and len({row.get("session") for row in rows}) == len(
        {row.get("session") for row in rows}
    )


def train_standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit median/mean/std on the training fold only. All-missing dims are dropped."""
    train = np.asarray(train, dtype=float)
    test = np.asarray(test, dtype=float)
    n_dim = train.shape[1]
    keep = []
    med = np.full(n_dim, np.nan)
    mean = np.full(n_dim, np.nan)
    std = np.full(n_dim, np.nan)
    for j in range(n_dim):
        col = train[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            continue
        keep.append(j)
        med[j] = float(np.median(finite))
        filled = np.where(np.isfinite(col), col, med[j])
        mean[j] = float(np.mean(filled))
        sd = float(np.std(filled))
        std[j] = sd if sd > 0 else 1.0
    keep_arr = np.asarray(keep, dtype=int)

    def apply(x: np.ndarray) -> np.ndarray:
        z = np.array(x, dtype=float, copy=True)
        for j in keep_arr:
            col = z[:, j]
            col = np.where(np.isfinite(col), col, med[j])
            z[:, j] = (col - mean[j]) / std[j]
        return z[:, keep_arr]

    info = {"keep": keep_arr.tolist(), "median": med.tolist(), "mean": mean.tolist(), "std": std.tolist()}
    return apply(train), apply(test), info


def score_with_reject(y_true: list[str], y_pred: list[str | None], classes: list[str]) -> dict[str, Any]:
    n = len(y_true)
    correct = 0
    reject = 0
    fn = {c: 0 for c in classes}
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    for yt, yp in zip(y_true, y_pred):
        if yp is None:
            reject += 1
            fn[yt] = fn.get(yt, 0) + 1
            continue
        if yp == yt:
            correct += 1
            tp[yt] = tp.get(yt, 0) + 1
        else:
            fn[yt] = fn.get(yt, 0) + 1
            fp[yp] = fp.get(yp, 0) + 1
    f1s = []
    for c in classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return {
        "n": n,
        "accuracy": correct / n if n else None,
        "n_reject": reject,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "note": "reject counts as error; F1 uses true-class FN",
    }


def trial_stft_coverage(
    t_dev_ms: np.ndarray,
    h: np.ndarray,
    valid: np.ndarray,
    reset: np.ndarray,
    start_ms: float,
    end_ms: float,
    median_dt_ms: float,
) -> dict[str, Any]:
    pairs = strict_pair_table(t_dev_ms, valid, h, reset, start_ms, end_ms, median_dt_ms)
    win = pairs["win_idx"]
    tone_ok = 0
    valid_win = 0
    cand_win = 0
    for k in USABLE_TONES:
        y = np.where(valid[k], h[k], np.nan + 1j * np.nan)
        st = tone_stft_features(t_dev_ms, y, valid[k], reset, win, median_dt_ms)
        w = st["windows"]["w0p5"]
        cand_win += int(w["n_candidate"])
        valid_win += int(w["n_valid"])
        if w["n_valid"] > 0:
            tone_ok += 1
    return {
        "n_frames": int(win.size),
        "n_time_pairs": int(pairs["n_time_pairs"]),
        "stft_tone_ok": tone_ok,
        "stft_valid_windows": valid_win,
        "stft_candidate_windows": cand_win,
        "trial_median_dt_ms": trial_median_dt_ms(t_dev_ms, start_ms, end_ms),
        "session_median_dt_ms": median_dt_ms,
        "n_usable_tones": len(USABLE_TONES),
    }


def audit_old_batch_coverage(config_path: Path) -> dict[str, Any]:
    index = build_batch_index(config_path)
    rows = []
    events = []
    for audited in index["files"]:
        raw = audited["raw"]
        med = audited["interval"]["dt_median_ms"]
        reset = audited["reset_flags"]
        spec = audited["file_spec"]
        for trial in audited["trials"]:
            cov = trial_stft_coverage(
                raw["t_dev_ms"],
                raw["h"],
                raw["valid"],
                reset,
                trial["start_ms"],
                trial["end_ms"],
                med,
            )
            row = {
                "trial_id": trial["trial_id"],
                "file": trial["file"],
                "gesture_file_level": trial["gesture"],
                "repeat_index": trial["repeat_index"],
                "start_ms": trial["start_ms"],
                "end_ms": trial["end_ms"],
                "duration_s": trial["duration_s"],
                "label_source": "file_level_old_batch",
                "usable_for_11class_train": False,
                **cov,
            }
            rows.append(row)
            events.append(
                {
                    "record_kind": "trial",
                    "batch": index["summary"]["batch"],
                    "file": trial["file"],
                    "trial_id": trial["trial_id"],
                    "gesture_file_level": spec.get("gesture"),
                    "start_ms": trial["start_ms"],
                    "end_ms": trial["end_ms"],
                    "duration_s": trial["duration_s"],
                    "start_event_index": trial.get("start_event_index"),
                    "end_event_index": trial.get("end_event_index"),
                    "label_status": "old_batch_file_level_only",
                    "note": "旧批次一类一文件，只作覆盖诊断，不作为十一类真值",
                }
            )
    return {
        "n_trials": len(rows),
        "rows": rows,
        "events": events,
        "index_summary": index["summary"],
        "note": "旧批次一类一文件，只作覆盖诊断，不拼成十一类训练集",
    }


def summarize_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    tone_ok = np.array([r["stft_tone_ok"] for r in rows], dtype=float)
    duration = np.array([r["duration_s"] for r in rows], dtype=float)
    by_gesture: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_gesture.setdefault(str(row["gesture_file_level"]), []).append(row)
    gesture_rows = []
    for gesture, items in by_gesture.items():
        vals = np.array([it["stft_tone_ok"] for it in items], dtype=float)
        durs = np.array([it["duration_s"] for it in items], dtype=float)
        gesture_rows.append(
            {
                "gesture_file_level": gesture,
                "n": len(items),
                "duration_median_s": float(np.median(durs)),
                "stft_tone_ok_median": float(np.median(vals)),
                "stft_tone_ok_min": int(np.min(vals)),
                "stft_tone_ok_max": int(np.max(vals)),
                "n_with_any_full_window": int(np.sum(vals > 0)),
            }
        )
    return {
        "n": len(rows),
        "duration_median_s": float(np.median(duration)),
        "stft_tone_ok_median": float(np.median(tone_ok)),
        "stft_tone_ok_min": int(np.min(tone_ok)),
        "stft_tone_ok_max": int(np.max(tone_ok)),
        "n_with_any_full_window": int(np.sum(tone_ok > 0)),
        "by_gesture": gesture_rows,
    }


def run_self_checks() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    events = [
        {"label": "action_start", "nearest_t_dev_ms": 1000},
        {"label": "action_end", "nearest_t_dev_ms": 3000},
        {"label": "action_start", "nearest_t_dev_ms": 4000},
        {"label": "action_end", "nearest_t_dev_ms": 6000},
        {"label": "action_start", "nearest_t_dev_ms": 7000},
        {"label": "action_end", "nearest_t_dev_ms": 9000},
    ]
    conf = [
        {"start_event_index": 0, "actual_gesture": "推", "cue_id": "c1"},
        {"start_event_index": 4, "actual_gesture": "拉", "cue_id": "c3"},
    ]
    packed = pair_events_with_confirmation(events, conf)
    trials = packed["trials"]
    checks["mixed_labels"] = [t["actual_gesture"] for t in trials] == ["推", None, "拉"]
    checks["missing_marker_no_shift"] = trials[2]["actual_gesture"] == "拉" and trials[1]["label_status"] == "unconfirmed"

    cues = [{"planned_gesture": "推", "actual_gesture": ""}]
    checks["cue_not_truth"] = cues_are_unconfirmed(cues)

    file_level = "推"
    mixed = pair_events_with_confirmation(events, [])
    checks["file_level_not_copied"] = all(t["actual_gesture"] is None for t in mixed["trials"]) and file_level == "推"

    rows = [
        {"trial_id": "a", "mother_id": "a", "date": "D1", "session": "D1S1"},
        {"trial_id": "a_ds", "mother_id": "a", "date": "D1", "session": "D1S1"},
        {"trial_id": "b", "mother_id": "b", "date": "D2", "session": "D2S1"},
    ]
    folded = assign_folds(rows, "leave_day")
    checks["derived_same_fold"] = (not mother_ids_cross_folds(folded)) and folded[0]["fold"] == folded[1]["fold"]

    restart_rows = [
        {"session": "D1S1", "trial_id": make_trial_id("D1S1", "fileA", 0), "start_ms": 1000.0},
        {"session": "D1S2", "trial_id": make_trial_id("D1S2", "fileB", 0), "start_ms": 1000.0},
    ]
    checks["cross_restart_not_merged"] = sessions_are_independent(restart_rows) and restart_rows[0]["trial_id"] != restart_rows[1]["trial_id"]

    rng = np.random.default_rng(0)
    train = rng.normal(size=(8, 4))
    train[:, 3] = np.nan
    test = rng.normal(size=(5, 4))
    ztr, zte, info = train_standardize(train, test)
    _zte_perm, _, info2 = train_standardize(train, test[::-1])
    checks["train_all_missing_dim_dropped"] = 3 not in info["keep"] and ztr.shape[1] == 3
    checks["test_permutation_keeps_train_transform"] = (
        info["keep"] == info2["keep"]
        and np.allclose(np.asarray(info["mean"], dtype=float), np.asarray(info2["mean"], dtype=float), equal_nan=True)
        and np.allclose(np.asarray(info["std"], dtype=float), np.asarray(info2["std"], dtype=float), equal_nan=True)
    )
    _ = zte

    scored = score_with_reject(["推", "拉", "推"], ["推", None, "拉"], ["推", "拉"])
    checks["reject_counts_as_error"] = scored["n_reject"] == 1 and scored["accuracy"] == 1 / 3

    from ble_analysis.ipt_diagnostic_correction import run_self_checks as correction_checks

    corr = correction_checks()
    checks["signed_stft_and_fold"] = bool(corr.get("stft_pos_balance") and corr.get("stft_fold_invariant"))
    checks["short_segment_guard"] = bool(corr.get("stft_short_missing"))

    t = np.arange(0, 90, 30, dtype=float)
    valid = np.zeros(t.size, dtype=bool)
    reset = np.zeros(t.size, dtype=bool)
    segs = continuous_segments(t, valid, reset, 30.0, np.arange(t.size))
    checks["all_missing_no_segment"] = segs == []

    required = [
        "mixed_labels",
        "missing_marker_no_shift",
        "cue_not_truth",
        "file_level_not_copied",
        "derived_same_fold",
        "cross_restart_not_merged",
        "train_all_missing_dim_dropped",
        "test_permutation_keeps_train_transform",
        "reject_counts_as_error",
        "signed_stft_and_fold",
        "short_segment_guard",
        "all_missing_no_segment",
    ]
    failed = [name for name in required if not checks.get(name)]
    checks["failed"] = failed
    checks["pass"] = len(failed) == 0
    return checks
