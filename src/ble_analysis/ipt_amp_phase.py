"""Amplitude / phase contribution diagnostics for IPT complex I/Q."""

from __future__ import annotations

from typing import Any

import numpy as np

from ble_analysis.ipt_batch import N_GRID, STRUCTURAL_GAP, slice_mask

EPS = np.finfo(np.float64).eps
ORIGINS_MAIN = ("H", "M", "Z", "Z_file")


def wrap_pi(delta: np.ndarray) -> np.ndarray:
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def decompose_pair(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Independent double-precision decomposition. EP is not formed as ET-EA."""
    x = np.asarray(x, dtype=np.complex128)
    y = np.asarray(y, dtype=np.complex128)
    a = np.abs(x)
    b = np.abs(y)
    q = y * np.conjugate(x)
    et = np.abs(y - x) ** 2
    ea = (b - a) ** 2
    ep = 2.0 * (a * b - np.real(q))
    delta = np.angle(q)
    return {"ET": et, "EA": ea, "EP": ep, "delta": delta, "q": q, "a": a, "b": b}


def identity_tolerance(x: np.ndarray, y: np.ndarray, h_x: np.ndarray, h_y: np.ndarray) -> np.ndarray:
    s = np.maximum.reduce(
        [
            np.abs(x) ** 2,
            np.abs(y) ** 2,
            np.abs(h_x) ** 2,
            np.abs(h_y) ** 2,
        ]
    )
    return 64.0 * EPS * s


def check_identity(dec: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, h_x: np.ndarray, h_y: np.ndarray) -> dict[str, Any]:
    et, ea, ep = dec["ET"], dec["EA"], dec["EP"]
    residual = et - ea - ep
    tol = identity_tolerance(x, y, h_x, h_y)
    finite = np.isfinite(et) & np.isfinite(ea) & np.isfinite(ep)
    all_zero = finite & (np.abs(x) == 0) & (np.abs(y) == 0)
    zero_ok = (~all_zero) | ((et == 0) & (ea == 0) & (ep == 0))
    neg_ea = finite & (ea < -tol)
    neg_ep = finite & (ep < -tol)
    over = finite & (np.abs(residual) > tol)
    # tiny negative rounding may be zeroed later
    return {
        "n": int(np.sum(finite)),
        "max_abs_residual": float(np.nanmax(np.abs(residual[finite]))) if np.any(finite) else 0.0,
        "n_over_tol": int(np.sum(over)),
        "n_neg_ea": int(np.sum(neg_ea)),
        "n_neg_ep": int(np.sum(neg_ep)),
        "n_zero_fail": int(np.sum(~zero_ok)),
        "pass": bool(np.sum(over) == 0 and np.sum(neg_ea) == 0 and np.sum(neg_ep) == 0 and np.sum(~zero_ok) == 0),
        "residual": residual,
        "tol": tol,
    }


def run_unit_checks() -> dict[str, Any]:
    cases = {}

    def rec(name, x, y, extra=None):
        x = np.asarray(x, dtype=np.complex128)
        y = np.asarray(y, dtype=np.complex128)
        dec = decompose_pair(x, y)
        chk = check_identity(dec, x, y, x, y)
        item = {
            "pass_identity": chk["pass"],
            "ET": np.asarray(dec["ET"]).tolist(),
            "EA": np.asarray(dec["EA"]).tolist(),
            "EP": np.asarray(dec["EP"]).tolist(),
            "delta": np.asarray(dec["delta"]).tolist(),
        }
        if extra:
            item.update(extra)
        cases[name] = item
        return dec

    rec("same_point", [1 + 1j], [1 + 1j])
    rec("same_dir_lengthen", [1 + 0j], [2 + 0j])
    rec("equal_mod_rotate", [1 + 0j], [1j])
    rec("opposite", [1 + 0j], [-1 + 0j])
    rec("one_end_zero", [0 + 0j], [1 + 1j])
    x = np.array([1 + 2j, 0.5 - 0.3j])
    y = np.array([1.2 + 1.7j, -0.2 + 0.4j])
    c = 3.0 - 1.5j
    d0 = decompose_pair(x, y)
    d1 = decompose_pair(x - c, y - c)
    rec(
        "fixed_translation",
        x,
        y,
        extra={
            "ET_invariant": bool(np.allclose(d0["ET"], d1["ET"], rtol=0, atol=1e-12)),
            "max_ET_diff": float(np.max(np.abs(d0["ET"] - d1["ET"]))),
        },
    )
    rot = np.exp(1j * 0.7)
    d2 = decompose_pair(x * rot, y * rot)
    rec(
        "global_rotation",
        x,
        y,
        extra={
            "decomposition_invariant": bool(
                np.allclose(d0["ET"], d2["ET"]) and np.allclose(d0["EA"], d2["EA"]) and np.allclose(d0["EP"], d2["EP"])
            )
        },
    )
    df = decompose_pair(x, y)
    db = decompose_pair(y, x)
    rec(
        "time_reverse",
        x,
        y,
        extra={
            "energy_order_reversed": bool(np.allclose(df["ET"], db["ET"])),
            "sign_flipped": bool(np.allclose(df["delta"], -db["delta"])),
        },
    )
    rec("missing_frame_placeholder", [np.nan + 1j * np.nan], [1 + 0j])

    passed = all(
        cases[k].get("pass_identity", True)
        and cases[k].get("ET_invariant", True)
        and cases[k].get("decomposition_invariant", True)
        and cases[k].get("energy_order_reversed", True)
        and cases[k].get("sign_flipped", True)
        for k in cases
        if k != "missing_frame_placeholder"
    )
    # missing frames produce nan; identity check should not crash
    miss = decompose_pair(np.array([np.nan + 1j * np.nan]), np.array([1 + 0j]))
    cases["missing_frame_placeholder"]["nan_outputs"] = bool(np.isnan(miss["ET"][0]))
    return {"pass": bool(passed and cases["missing_frame_placeholder"]["nan_outputs"]), "cases": cases}


def valid_tones() -> np.ndarray:
    return np.array([k for k in range(N_GRID) if k not in STRUCTURAL_GAP], dtype=int)


def complex_mean(h_tone: np.ndarray, valid_tone: np.ndarray) -> complex | None:
    mask = valid_tone & np.isfinite(h_tone.real) & np.isfinite(h_tone.imag)
    if int(mask.sum()) == 0:
        return None
    return complex(np.mean(h_tone[mask]))


def origin_series(h: np.ndarray, valid: np.ndarray, origin: str, center: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    x = h.copy()
    if origin == "H":
        return x, valid.copy()
    if center is None:
        return np.full_like(h, np.nan + 1j * np.nan), np.zeros_like(valid)
    x = h - center[:, None]
    v = valid & np.isfinite(center.real)[:, None]
    x[~v] = np.nan + 1j * np.nan
    return x, v


def file_reference(h: np.ndarray, valid: np.ndarray, t_dev_ms: np.ndarray, start_ms: float, end_ms: float) -> tuple[np.ndarray, np.ndarray]:
    mask = slice_mask(t_dev_ms, start_ms, end_ms)
    center = np.full(N_GRID, np.nan + 1j * np.nan, dtype=np.complex128)
    ok = np.zeros(N_GRID, dtype=bool)
    n_need = 3
    for k in valid_tones():
        m = mask & valid[k]
        n = int(m.sum())
        expected = max(n_need, int(np.ceil(0.5 * max(int(mask.sum()), 1))))
        if n >= n_need and n >= 0.5 * max(int(mask.sum()), 1):
            center[k] = complex_mean(h[k, mask], valid[k, mask])
            ok[k] = True
        elif n >= n_need:
            # still allow if at least 3 and half of expected frames in the static window
            if n >= 0.5 * expected:
                center[k] = complex_mean(h[k, mask], valid[k, mask])
                ok[k] = True
    return center, ok


def trial_mean_reference(h: np.ndarray, valid: np.ndarray, t_dev_ms: np.ndarray, start_ms: float, end_ms: float) -> tuple[np.ndarray, np.ndarray]:
    return file_reference(h, valid, t_dev_ms, start_ms, end_ms)


def adjacent_pair_table(
    t_dev_ms: np.ndarray,
    reset_flags: np.ndarray,
    median_dt_ms: float,
    start_ms: float,
    end_ms: float,
) -> dict[str, np.ndarray]:
    """Adjacent original-frame pairs whose midpoint falls in [start, end)."""
    n = t_dev_ms.size
    if n < 2:
        empty = np.array([], dtype=int)
        return {"i0": empty, "i1": empty, "t_mid_ms": np.array([]), "dt_ms": np.array([]), "pair_ok_time": np.array([], dtype=bool)}
    i0 = np.arange(n - 1)
    i1 = i0 + 1
    dt = t_dev_ms[i1] - t_dev_ms[i0]
    t_mid = 0.5 * (t_dev_ms[i0] + t_dev_ms[i1])
    in_win = (t_mid >= start_ms) & (t_mid < end_ms)
    time_ok = (dt > 0) & (dt <= 1.5 * median_dt_ms) & (~reset_flags[i0]) & (~reset_flags[i1])
    keep = in_win
    return {
        "i0": i0[keep],
        "i1": i1[keep],
        "t_mid_ms": t_mid[keep],
        "dt_ms": dt[keep],
        "pair_ok_time": time_ok[keep],
    }


def safe_ratio(num: float, den: float) -> float | None:
    if den is None or not np.isfinite(den) or den == 0:
        return None
    if num is None or not np.isfinite(num):
        return None
    return float(num / den)


def nanmedian(x) -> float | None:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def iqr(x) -> float | None:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def progress_bin_index(t_mid_ms: np.ndarray, start_ms: float, end_ms: float, n_bins: int) -> np.ndarray:
    dur = end_ms - start_ms
    if dur <= 0:
        return np.full(t_mid_ms.shape, -1, dtype=int)
    p = (t_mid_ms - start_ms) / dur
    idx = np.floor(p * n_bins).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)
    idx[(p < 0) | (p >= 1)] = -1
    return idx
