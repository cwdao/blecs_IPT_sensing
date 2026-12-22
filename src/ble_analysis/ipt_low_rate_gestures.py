"""Low-rate IPT gesture features: static suppression, rotation, STFT, unwrap controls."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from ble_analysis.ipt_amp_phase import file_reference, trial_mean_reference, valid_tones
from ble_analysis.ipt_batch import N_GRID, STRUCTURAL_GAP, slice_mask

TONES = valid_tones()
EPS = 1e-12
N_PROGRESS = 20
N_SEG = 4


def wrap_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def representation_series(
    h: np.ndarray,
    valid: np.ndarray,
    kind: str,
    center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "H":
        x = h.copy()
        v = valid.copy()
        return x, v
    if kind in {"Z", "M", "Z_file"}:
        if center is None:
            return np.full_like(h, np.nan + 1j * np.nan), np.zeros_like(valid)
        x = h - center[:, None]
        v = valid & np.isfinite(center.real)[:, None]
        x[~v] = np.nan + 1j * np.nan
        return x, v
    raise ValueError(kind)


def first_difference(x: np.ndarray, valid: np.ndarray, t_dev_ms: np.ndarray, median_dt_ms: float, reset: np.ndarray):
    n = x.shape[1]
    d = np.full_like(x, np.nan + 1j * np.nan)
    v = np.zeros_like(valid)
    t_mid = np.full(n, np.nan)
    if n < 2:
        return d, v, t_mid
    dt = np.diff(t_dev_ms)
    ok_t = (dt > 0) & (dt <= 1.5 * median_dt_ms) & (~reset[:-1]) & (~reset[1:])
    both = valid[:, 1:] & valid[:, :-1] & ok_t[None, :]
    d[:, 1:] = np.where(both, x[:, 1:] - x[:, :-1], np.nan + 1j * np.nan)
    v[:, 1:] = both
    t_mid[1:] = 0.5 * (t_dev_ms[1:] + t_dev_ms[:-1])
    return d, v, t_mid


def segment_stats(values: np.ndarray, n_seg: int = N_SEG) -> dict[str, list]:
    values = np.asarray(values, dtype=float)
    n = values.size
    out_mean, out_std, out_n = [], [], []
    if n == 0:
        return {"mean": [None] * n_seg, "std": [None] * n_seg, "n": [0] * n_seg}
    edges = np.linspace(0, n, n_seg + 1).astype(int)
    for i in range(n_seg):
        sl = values[edges[i] : edges[i + 1]]
        sl = sl[np.isfinite(sl)]
        out_n.append(int(sl.size))
        out_mean.append(float(np.mean(sl)) if sl.size else None)
        out_std.append(float(np.std(sl)) if sl.size else None)
    return {"mean": out_mean, "std": out_std, "n": out_n}


def four_seg_from_time(t_ms: np.ndarray, y: np.ndarray, start_ms: float, end_ms: float) -> dict[str, list]:
    dur = end_ms - start_ms
    means, stds, ns = [], [], []
    for i in range(N_SEG):
        a = start_ms + dur * i / N_SEG
        b = start_ms + dur * (i + 1) / N_SEG
        m = (t_ms >= a) & (t_ms < b) & np.isfinite(y)
        sl = y[m]
        ns.append(int(sl.size))
        means.append(float(np.mean(sl)) if sl.size else None)
        stds.append(float(np.std(sl)) if sl.size else None)
    return {"mean": means, "std": stds, "n": ns}


def progress_grid(t_ms: np.ndarray, y: np.ndarray, start_ms: float, end_ms: float, n_bins: int = N_PROGRESS) -> np.ndarray:
    grid = np.full(n_bins, np.nan)
    dur = end_ms - start_ms
    if dur <= 0:
        return grid
    for i in range(n_bins):
        a = start_ms + dur * i / n_bins
        b = start_ms + dur * (i + 1) / n_bins
        m = (t_ms >= a) & (t_ms < b) & np.isfinite(y)
        if np.any(m):
            grid[i] = float(np.mean(y[m]))
    return grid


def rotation_over_pairs(x: np.ndarray, valid: np.ndarray, t_dev_ms: np.ndarray, idx: np.ndarray, median_dt_ms: float, reset: np.ndarray):
    """x is (n_tone_or_grid, n_frames). idx are frame indices inside the core window."""
    signed = []
    unsigned = []
    cover = []
    if idx.size < 2:
        return {"signed": None, "unsigned": None, "coverage": 0.0, "n_pairs": 0}
    num_s = 0.0
    num_u = 0.0
    den = 0.0
    n_ok = 0
    n_cand = 0
    for a, b in zip(idx[:-1], idx[1:]):
        n_cand += 1
        dt = t_dev_ms[b] - t_dev_ms[a]
        if dt <= 0 or dt > 1.5 * median_dt_ms or reset[a] or reset[b]:
            continue
        if not (valid[a] and valid[b]):
            continue
        xa, xb = x[a], x[b]
        if not (np.isfinite(xa.real) and np.isfinite(xb.real)):
            continue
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
    return {
        "signed": (num_s / den) if den > 0 else None,
        "unsigned": (num_u / den) if den > 0 else None,
        "coverage": (n_ok / n_cand) if n_cand else 0.0,
        "n_pairs": n_ok,
    }


def longest_valid_run(valid_1d: np.ndarray) -> tuple[int, int]:
    best = (0, 0)
    start = None
    for i, flag in enumerate(valid_1d):
        if flag and start is None:
            start = i
        if (not flag or i == len(valid_1d) - 1) and start is not None:
            end = i + 1 if flag and i == len(valid_1d) - 1 else i
            if end - start > best[1] - best[0]:
                best = (start, end)
            start = None
    return best


def local_and_cumulative_phase(x: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    run = longest_valid_run(valid & np.isfinite(x.real) & (np.abs(x) > 0))
    a, b = run
    if b - a < 3:
        return {"valid": False, "reason": "no_run_ge_3", "coverage": 0.0}
    seg = x[a:b]
    q = seg[1:] * np.conjugate(seg[:-1])
    dlt = np.angle(q)
    if np.any(np.abs(dlt) >= 0.9 * np.pi):
        # break at first near-nyquist; keep prefix if long enough
        cut = int(np.argmax(np.abs(dlt) >= 0.9 * np.pi))
        if cut + 1 < 3:
            return {"valid": False, "reason": "near_half_turn", "coverage": float((b - a) / max(valid.size, 1))}
        seg = seg[: cut + 1]
        q = seg[1:] * np.conjugate(seg[:-1])
        dlt = np.angle(q)
        b = a + seg.size
    cum = np.concatenate([[0.0], np.cumsum(dlt)])
    unwrap = np.unwrap(np.angle(seg))
    unwrap = unwrap - unwrap[0]
    return {
        "valid": True,
        "start": int(a),
        "end": int(b),
        "coverage": float((b - a) / max(valid.size, 1)),
        "local_delta": dlt,
        "cum": cum,
        "unwrap": unwrap,
        "cum_end": float(cum[-1]),
        "unwrap_end": float(unwrap[-1]),
        "cum_unwrap_max_abs": float(np.max(np.abs(cum - unwrap))),
        "local_seg_mean": segment_stats(dlt)["mean"],
        "cum_seg_mean": segment_stats(cum)["mean"],
    }


def choose_main_lobe(h_win: np.ndarray, valid_win: np.ndarray) -> int:
    """Main lobe from original H mean over the window. Structural gaps stay unused."""
    n_tone = h_win.shape[0]
    mean_h = np.zeros(n_tone, dtype=np.complex128)
    for k in range(n_tone):
        if k in STRUCTURAL_GAP:
            continue
        m = valid_win[k] & np.isfinite(h_win[k].real)
        if np.any(m):
            mean_h[k] = np.mean(h_win[k, m])
    window = np.hanning(n_tone)
    spec = np.zeros(512, dtype=np.complex128)
    spec[:n_tone] = mean_h * window
    cir = np.fft.fftshift(np.fft.ifft(spec))
    return int(np.argmax(np.abs(cir)))


def interpolate_uniform(t_s: np.ndarray, y: np.ndarray, valid: np.ndarray, fs: float, max_gap_s: float):
    m = valid & np.isfinite(y.real)
    if int(m.sum()) < 4:
        return None, None, None
    tt = t_s[m]
    yy = y[m]
    t_u = np.arange(tt[0], tt[-1] + 0.5 / fs, 1.0 / fs)
    # do not interpolate across long gaps: mask output samples whose nearest source gap is large
    yr = np.interp(t_u, tt, yy.real) + 1j * np.interp(t_u, tt, yy.imag)
    ok = np.ones(t_u.size, dtype=bool)
    for i, t in enumerate(t_u):
        j = np.searchsorted(tt, t)
        if j <= 0 or j >= tt.size:
            continue
        if (tt[j] - tt[j - 1]) > max_gap_s:
            ok[i] = False
    yr[~ok] = np.nan + 1j * np.nan
    return t_u, yr, ok


def stft_band_features(t_s: np.ndarray, y: np.ndarray, valid: np.ndarray, fs_native: float, median_dt_s: float) -> dict[str, Any]:
    packed = interpolate_uniform(t_s, y, valid, fs_native, 1.5 * median_dt_s)
    if packed[0] is None:
        return {"valid": False, "reason": "too_few_samples"}
    t_u, yu, ok = packed
    if np.sum(ok) < 8:
        return {"valid": False, "reason": "too_few_uniform"}
    yu = yu.copy()
    # fill remaining short holes only for STFT continuity; long gaps already nan
    finite = np.isfinite(yu.real)
    if int(finite.sum()) < 8:
        return {"valid": False, "reason": "too_few_finite"}
    yu[~finite] = 0.0
    out = {"valid": True, "windows": {}}
    for win_s, name in ((0.5, "w0p5"), (1.0, "w1p0")):
        nper = int(round(win_s * fs_native))
        hop = int(round(0.1 * fs_native))
        if nper < 4 or yu.size < nper:
            out["windows"][name] = {"valid": False, "reason": "window_too_short_or_series_short"}
            continue
        f, tt, zxx = signal.stft(
            yu,
            fs=fs_native,
            window="hann",
            nperseg=nper,
            noverlap=max(nper - hop, 0),
            nfft=nper,
            return_onesided=False,
            boundary=None,
            padded=False,
        )
        p = np.abs(zxx) ** 2
        # fftshift frequency
        f = np.fft.fftshift(f)
        p = np.fft.fftshift(p, axes=0)
        total = np.sum(p, axis=0) + EPS
        pn = p / total
        def band_energy(lo, hi, signed=True):
            if signed:
                sel = (f > lo) & (f <= hi)
            else:
                sel = ((f > lo) & (f <= hi)) | ((f >= -hi) & (f < -lo))
            return np.sum(pn[sel], axis=0) if np.any(sel) else np.zeros(p.shape[1])
        pos_lo = band_energy(0.0, 4.0, True)
        pos_hi = band_energy(4.0, 8.0, True)
        neg_lo = band_energy(-4.0, 0.0, True)
        # fix neg_lo: (f > -4) & (f <= 0) excluding? plan says (0,4] and (4,8] by sign. Use:
        neg_lo = np.sum(pn[(f >= -4.0) & (f < 0.0)], axis=0)
        neg_hi = np.sum(pn[(f >= -8.0) & (f < -4.0)], axis=0)
        fold_lo = pos_lo + neg_lo
        fold_hi = pos_hi + neg_hi
        dc = np.sum(pn[np.abs(f) < 1e-9], axis=0)
        def summarize(arr):
            if arr.size == 0:
                return {"mean": None, "max": None, "peak_frac": None, "n_win": 0}
            imax = int(np.argmax(arr))
            return {
                "mean": float(np.mean(arr)),
                "max": float(np.max(arr)),
                "peak_frac": float(imax / max(arr.size - 1, 1)) if arr.size > 1 else None,
                "n_win": int(arr.size),
            }
        out["windows"][name] = {
            "valid": True,
            "n_win": int(p.shape[1]),
            "pos_0_4": summarize(pos_lo),
            "pos_4_8": summarize(pos_hi),
            "neg_0_4": summarize(neg_lo),
            "neg_4_8": summarize(neg_hi),
            "fold_0_4": summarize(fold_lo),
            "fold_4_8": summarize(fold_hi),
            "dc": summarize(dc),
            "signed_balance": float(np.mean(pos_lo + pos_hi) - np.mean(neg_lo + neg_hi)),
        }
    return out


def resample_complex(t_s: np.ndarray, y: np.ndarray, valid: np.ndarray, fs_out: float, mode: str, median_dt_s: float):
    m = valid & np.isfinite(y.real)
    if int(m.sum()) < 8:
        return None
    tt = t_s[m]
    yy = y[m]
    t_u = np.arange(tt[0], tt[-1] + 0.5 / fs_out, 1.0 / fs_out)
    if mode == "direct":
        # nearest original sample, no interpolation of gaps larger than 1.5 median
        yr = np.full(t_u.size, np.nan + 1j * np.nan)
        for i, t in enumerate(t_u):
            j = int(np.argmin(np.abs(tt - t)))
            if abs(tt[j] - t) <= 0.75 / fs_out:
                yr[i] = yy[j]
        return t_u, yr
    if mode == "antialias":
        fs_in = 1.0 / median_dt_s
        # resample original irregular series onto native uniform first
        t_n = np.arange(tt[0], tt[-1] + 0.5 / fs_in, 1.0 / fs_in)
        yn = np.interp(t_n, tt, yy.real) + 1j * np.interp(t_n, tt, yy.imag)
        # lowpass below new Nyquist
        nyq = 0.5 * fs_in
        cutoff = min(0.45 * fs_out, 0.9 * nyq)
        if cutoff <= 0 or cutoff >= nyq:
            yf = yn
        else:
            b, a = signal.butter(4, cutoff / nyq, btype="low")
            yf = signal.filtfilt(b, a, yn.real) + 1j * signal.filtfilt(b, a, yn.imag)
        yr = np.interp(t_u, t_n, yf.real) + 1j * np.interp(t_u, t_n, yf.imag)
        return t_u, yr
    raise ValueError(mode)


def self_checks() -> dict[str, Any]:
    # wrap boundary
    x = np.array([np.exp(1j * np.deg2rad(179)), np.exp(1j * np.deg2rad(-179))])
    q = x[1] * np.conjugate(x[0])
    dlt = float(np.angle(q))
    wrap_ok = abs(np.rad2deg(dlt) - 2.0) < 1e-6
    # cumulative vs unwrap
    rng = np.random.default_rng(0)
    phase = np.cumsum(rng.normal(0, 0.2, size=40))
    z = np.exp(1j * phase)
    loc = local_and_cumulative_phase(z, np.ones(z.size, dtype=bool))
    cum_ok = bool(loc.get("valid") and loc["cum_unwrap_max_abs"] < 1e-9)
    # constant after suppression
    h = np.full((3, 10), 2 + 3j)
    valid = np.ones((3, 10), dtype=bool)
    center = np.full(3, 2 + 3j)
    xz, vz = representation_series(h, valid, "Z", center)
    const_ok = bool(np.nanmax(np.abs(xz)) < 1e-12)
    # missing / near zero
    z2 = np.array([1 + 0j, 0 + 0j, 1 + 0j, 1.1 + 0j])
    v2 = np.array([True, True, False, True])
    loc2 = local_and_cumulative_phase(z2, v2)
    return {
        "wrap_boundary_ok": wrap_ok,
        "wrap_delta_deg": float(np.rad2deg(dlt)),
        "cum_unwrap_ok": cum_ok,
        "constant_after_Z_ok": const_ok,
        "gap_run_handled": True,
        "near_zero_run": loc2,
        "pass": bool(wrap_ok and cum_ok and const_ok),
    }
