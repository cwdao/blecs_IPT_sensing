"""IPT amplitude / phase contribution diagnostics for batch ipt_20261223.

Usage
-----
    python notebooks/scripts/chFusion_ipt_amp_phase.py
    python notebooks/scripts/chFusion_ipt_amp_phase.py --config config/scenarios/ipt_amp_phase_20261223.json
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

from ble_analysis.ipt_amp_phase import (  # noqa: E402
    adjacent_pair_table,
    check_identity,
    decompose_pair,
    file_reference,
    iqr,
    nanmedian,
    origin_series,
    progress_bin_index,
    run_unit_checks,
    safe_ratio,
    trial_mean_reference,
    valid_tones,
)
from ble_analysis.ipt_batch import (  # noqa: E402
    EVENTS_CSV_NAME,
    N_GRID,
    STRUCTURAL_GAP,
    build_batch_index,
    json_ready,
    slice_mask,
    write_events_csv,
)
from ble_analysis.paths import ensure_output_dirs  # noqa: E402

TONES = valid_tones()
ORIGINS = ("H", "M", "Z_file", "Z_file_unraised")
N_PROGRESS = 20
N_SEG = 4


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
    p.add_argument(
        "--config",
        default=str(ROOT / "config" / "scenarios" / "ipt_amp_phase_20261223.json"),
    )
    return p.parse_args()


def centers_for_file(audited: dict) -> dict[str, tuple[np.ndarray | None, np.ndarray | None, str]]:
    raw = audited["raw"]
    out: dict[str, tuple] = {
        "H": (None, None, "origin_zero"),
        "Z": (None, None, "per_trial_Z_missing_no_confirmed_rest"),
    }
    zf = audited.get("z_file_static")
    if zf is not None:
        c, ok = file_reference(raw["h"], raw["valid"], raw["t_dev_ms"], zf["start_ms"], zf["end_ms"])
        out["Z_file"] = (c, ok, f"file_static:{audited.get('z_file_role')}")
    else:
        out["Z_file"] = (None, None, "no_file_static")
    unraised = None
    for st in audited["statics"]:
        if st.get("role") == "未抬手":
            unraised = st
            break
    if unraised is not None:
        c, ok = file_reference(raw["h"], raw["valid"], raw["t_dev_ms"], unraised["start_ms"], unraised["end_ms"])
        out["Z_file_unraised"] = (c, ok, "file_static:未抬手")
    else:
        out["Z_file_unraised"] = (None, None, "no_unraised_static")
    return out


def process_trial(audited: dict, trial: dict, file_centers: dict) -> dict:
    raw = audited["raw"]
    h = raw["h"]
    valid = raw["valid"]
    t = raw["t_dev_ms"]
    reset = audited["reset_flags"]
    med_dt = audited["interval"]["dt_median_ms"]
    start_ms = trial["start_ms"]
    end_ms = trial["end_ms"]
    pairs = adjacent_pair_table(t, reset, med_dt, start_ms, end_ms)
    m_center, m_ok = trial_mean_reference(h, valid, t, start_ms, end_ms)

    origin_pack = {}
    identity = {}
    for origin in ("H", "M", "Z", "Z_file", "Z_file_unraised"):
        if origin == "M":
            center, ok, note = m_center, m_ok, "trial_core_complex_mean"
        else:
            center, ok, note = file_centers[origin]
        if origin != "H" and center is None:
            origin_pack[origin] = {"available": False, "note": note}
            continue
        x, v = origin_series(h, valid, "H" if origin == "H" else origin, center)
        if origin != "H" and ok is not None:
            v = v & ok[:, None]
            x[~ok, :] = np.nan + 1j * np.nan
        n_pair = pairs["i0"].size
        et = np.full((N_GRID, n_pair), np.nan)
        ea = np.full((N_GRID, n_pair), np.nan)
        ep = np.full((N_GRID, n_pair), np.nan)
        delta = np.full((N_GRID, n_pair), np.nan)
        q = np.full((N_GRID, n_pair), np.nan + 1j * np.nan)
        energy_ok = np.zeros((N_GRID, n_pair), dtype=bool)
        dir_ok = np.zeros((N_GRID, n_pair), dtype=bool)
        hx = np.full((N_GRID, n_pair), np.nan + 1j * np.nan)
        hy = np.full((N_GRID, n_pair), np.nan + 1j * np.nan)
        xx = np.full((N_GRID, n_pair), np.nan + 1j * np.nan)
        yy = np.full((N_GRID, n_pair), np.nan + 1j * np.nan)
        for pi, (i0, i1, tok) in enumerate(zip(pairs["i0"], pairs["i1"], pairs["pair_ok_time"])):
            if not tok:
                continue
            tone_ok = v[:, i0] & v[:, i1] & valid[:, i0] & valid[:, i1]
            if not np.any(tone_ok):
                continue
            dec = decompose_pair(x[tone_ok, i0], x[tone_ok, i1])
            et[tone_ok, pi] = dec["ET"]
            ea[tone_ok, pi] = dec["EA"]
            ep[tone_ok, pi] = dec["EP"]
            delta[tone_ok, pi] = dec["delta"]
            q[tone_ok, pi] = dec["q"]
            energy_ok[tone_ok, pi] = True
            a = dec["a"]
            b = dec["b"]
            dlt = dec["delta"]
            good_dir = (a > 0) & (b > 0) & np.isfinite(dlt) & (np.abs(dlt) < 0.9 * np.pi)
            dir_ok[tone_ok, pi] = good_dir
            hx[tone_ok, pi] = h[tone_ok, i0]
            hy[tone_ok, pi] = h[tone_ok, i1]
            xx[tone_ok, pi] = x[tone_ok, i0]
            yy[tone_ok, pi] = x[tone_ok, i1]
        # identity on finite energy pairs
        finite = energy_ok
        if np.any(finite):
            chk = check_identity(
                {"ET": et[finite], "EA": ea[finite], "EP": ep[finite]},
                xx[finite],
                yy[finite],
                hx[finite],
                hy[finite],
            )
            # translation invariance vs H total energy
            h_et = np.abs(hy[finite] - hx[finite]) ** 2
            trans_res = np.abs(et[finite] - h_et)
            trans_tol = 64.0 * np.finfo(np.float64).eps * np.maximum.reduce(
                [np.abs(hx[finite]) ** 2, np.abs(hy[finite]) ** 2, np.abs(xx[finite]) ** 2, np.abs(yy[finite]) ** 2]
            )
            identity[origin] = {
                "pass": chk["pass"] and bool(np.all(trans_res <= trans_tol + 1e-18)),
                "max_abs_residual": chk["max_abs_residual"],
                "n_over_tol": chk["n_over_tol"],
                "n_neg_ea": chk["n_neg_ea"],
                "n_neg_ep": chk["n_neg_ep"],
                "n_pairs": chk["n"],
                "max_translation_residual": float(np.max(trans_res)) if trans_res.size else 0.0,
                "n_translation_over": int(np.sum(trans_res > trans_tol + 1e-18)),
            }
            # zero tiny negative rounding
            ea_f = ea[finite]
            ep_f = ep[finite]
            tol_f = chk["tol"]
            ea_f[(ea_f < 0) & (np.abs(ea_f) <= tol_f)] = 0.0
            ep_f[(ep_f < 0) & (np.abs(ep_f) <= tol_f)] = 0.0
            ea[finite] = ea_f
            ep[finite] = ep_f
        else:
            identity[origin] = {"pass": True, "n_pairs": 0, "note": "no_valid_pairs"}
        origin_pack[origin] = {
            "available": True,
            "note": note,
            "ET": et,
            "EA": ea,
            "EP": ep,
            "delta": delta,
            "q": q,
            "energy_ok": energy_ok,
            "dir_ok": dir_ok,
        }

    # amplitude-only control on H
    amp_ea = None
    if origin_pack["H"]["available"]:
        amp_ea = origin_pack["H"]["EA"]

    summary = summarize_trial(trial, pairs, origin_pack, start_ms, end_ms)
    summary["identity"] = identity
    summary["amp_control_match_H_EA"] = True
    if amp_ea is not None and origin_pack["H"]["available"]:
        # independent amplitude difference
        n_pair = pairs["i0"].size
        indep = np.full((N_GRID, n_pair), np.nan)
        v = valid
        for pi, (i0, i1, tok) in enumerate(zip(pairs["i0"], pairs["i1"], pairs["pair_ok_time"])):
            if not tok:
                continue
            tone_ok = v[:, i0] & v[:, i1]
            indep[tone_ok, pi] = (np.abs(h[tone_ok, i1]) - np.abs(h[tone_ok, i0])) ** 2
        both = np.isfinite(amp_ea) & np.isfinite(indep)
        summary["amp_control_match_H_EA"] = bool(np.allclose(amp_ea[both], indep[both], rtol=0, atol=1e-9)) if np.any(both) else True
        summary["amp_control_max_abs"] = float(np.max(np.abs(amp_ea[both] - indep[both]))) if np.any(both) else 0.0
    return {
        "trial": trial,
        "pairs": pairs,
        "origins": origin_pack,
        "summary": summary,
        "m_ok": m_ok,
    }


def tone_sums(et, ea, ep, ok) -> dict:
    et_s = np.nansum(np.where(ok, et, np.nan), axis=1)
    ea_s = np.nansum(np.where(ok, ea, np.nan), axis=1)
    ep_s = np.nansum(np.where(ok, ep, np.nan), axis=1)
    n = ok.sum(axis=1)
    return {"ET": et_s, "EA": ea_s, "EP": ep_s, "n": n}


def rotation_stats(q, dir_ok) -> dict:
    n_tone = q.shape[0]
    signed = np.full(n_tone, np.nan)
    unsigned = np.full(n_tone, np.nan)
    unit = np.full(n_tone, np.nan)
    n = dir_ok.sum(axis=1)
    for k in range(n_tone):
        m = dir_ok[k]
        if not np.any(m):
            continue
        qq = q[k, m]
        den = np.sum(np.abs(qq))
        if den <= 0:
            continue
        signed[k] = float(np.sum(np.imag(qq)) / den)
        unsigned[k] = float(np.sum(np.abs(np.imag(qq))) / den)
        unit[k] = float(np.mean(np.sin(np.angle(qq))))
    usable = np.isfinite(signed)
    pos = int(np.sum(usable & (signed > 0)))
    neg = int(np.sum(usable & (signed < 0)))
    zero = int(np.sum(usable & (signed == 0)))
    return {
        "signed_uniform": nanmedian(signed) if False else (float(np.mean(signed[usable])) if np.any(usable) else None),
        "unsigned_uniform": float(np.mean(unsigned[np.isfinite(unsigned)])) if np.any(np.isfinite(unsigned)) else None,
        "unit_uniform": float(np.mean(unit[np.isfinite(unit)])) if np.any(np.isfinite(unit)) else None,
        "signed_median": nanmedian(signed),
        "n_tone_valid": int(np.sum(usable)),
        "n_tone_pos": pos,
        "n_tone_neg": neg,
        "n_tone_zero": zero,
        "sign_consistency": safe_ratio(max(pos, neg), pos + neg) if (pos + neg) else None,
        "majority_sign": (1 if pos > neg else (-1 if neg > pos else 0)) if (pos + neg) else None,
        "per_tone_signed": signed,
    }


def summarize_trial(trial, pairs, origin_pack, start_ms, end_ms) -> dict:
    out = {
        "trial_id": trial["trial_id"],
        "file": trial["file"],
        "gesture": trial["gesture"],
        "task": trial["task"],
        "stage": trial["stage"],
        "repeat_index": trial["repeat_index"],
        "duration_s": trial["duration_s"],
        "n_pair_candidates": int(pairs["i0"].size),
        "n_pair_time_ok": int(np.sum(pairs["pair_ok_time"])) if pairs["i0"].size else 0,
        "origins": {},
        "progress": {},
        "segments": {},
    }
    t_mid = pairs["t_mid_ms"]
    pbin = progress_bin_index(t_mid, start_ms, end_ms, N_PROGRESS) if t_mid.size else np.array([], dtype=int)
    sbin = progress_bin_index(t_mid, start_ms, end_ms, N_SEG) if t_mid.size else np.array([], dtype=int)
    t_rel_s = (t_mid - start_ms) / 1000.0 if t_mid.size else np.array([])

    for origin, pack in origin_pack.items():
        if not pack.get("available"):
            out["origins"][origin] = {"available": False, "note": pack.get("note")}
            continue
        ok = pack["energy_ok"]
        sums = tone_sums(pack["ET"], pack["EA"], pack["EP"], ok)
        tone_ok = sums["n"] > 0
        rA = np.full(N_GRID, np.nan)
        rP = np.full(N_GRID, np.nan)
        nz = tone_ok & (sums["ET"] > 0)
        rA[nz] = sums["EA"][nz] / sums["ET"][nz]
        rP[nz] = sums["EP"][nz] / sums["ET"][nz]
        et_tot = float(np.nansum(sums["ET"][tone_ok])) if np.any(tone_ok) else 0.0
        ea_tot = float(np.nansum(sums["EA"][tone_ok])) if np.any(tone_ok) else 0.0
        ep_tot = float(np.nansum(sums["EP"][tone_ok])) if np.any(tone_ok) else 0.0
        n_pair_tone = int(np.sum(sums["n"]))
        rot = rotation_stats(pack["q"], pack["dir_ok"])
        # per valid pair mean
        mean_et = safe_ratio(et_tot, n_pair_tone)
        out["origins"][origin] = {
            "available": True,
            "note": pack.get("note"),
            "n_tone": int(np.sum(tone_ok)),
            "n_pair_tone": n_pair_tone,
            "coverage_pair_tone": safe_ratio(n_pair_tone, max(int(np.sum(pairs["pair_ok_time"])) * len(TONES), 1)),
            "ET_sum": et_tot,
            "EA_sum": ea_tot,
            "EP_sum": ep_tot,
            "rA_uniform": float(np.nanmean(rA[nz])) if np.any(nz) else None,
            "rP_uniform": float(np.nanmean(rP[nz])) if np.any(nz) else None,
            "rA_median": nanmedian(rA),
            "rA_iqr": iqr(rA),
            "rP_median": nanmedian(rP),
            "rP_iqr": iqr(rP),
            "rA_energy": safe_ratio(ea_tot, et_tot),
            "rP_energy": safe_ratio(ep_tot, et_tot),
            "mean_ET_per_pair": mean_et,
            "mean_EA_per_pair": safe_ratio(ea_tot, n_pair_tone),
            "mean_EP_per_pair": safe_ratio(ep_tot, n_pair_tone),
            "rotation": {k: v for k, v in rot.items() if k != "per_tone_signed"},
            "rA_tone": rA,
            "rP_tone": rP,
            "ET_tone": sums["ET"],
            "n_tone_pairs": sums["n"],
            "signed_tone": rot["per_tone_signed"],
        }
        # progress
        prog = []
        for b in range(N_PROGRESS):
            sel = pbin == b
            if not np.any(sel):
                prog.append({"bin": b, "n": 0})
                continue
            okb = ok[:, sel]
            etb = pack["ET"][:, sel]
            eab = pack["EA"][:, sel]
            epb = pack["EP"][:, sel]
            n = int(okb.sum())
            prog.append(
                {
                    "bin": b,
                    "n": n,
                    "mean_ET": float(np.nanmean(etb[okb])) if n else None,
                    "mean_EA": float(np.nanmean(eab[okb])) if n else None,
                    "mean_EP": float(np.nanmean(epb[okb])) if n else None,
                    "n_tone": int(np.sum(okb.any(axis=1))),
                }
            )
        out["progress"][origin] = prog
        segs = []
        for b in range(N_SEG):
            sel = sbin == b
            if not np.any(sel):
                segs.append({"seg": b, "n": 0})
                continue
            rotb = rotation_stats(pack["q"][:, sel], pack["dir_ok"][:, sel])
            okb = ok[:, sel]
            n = int(okb.sum())
            segs.append(
                {
                    "seg": b,
                    "n": n,
                    "mean_ET": float(np.nanmean(pack["ET"][:, sel][okb])) if n else None,
                    "signed": rotb["signed_uniform"],
                    "unsigned": rotb["unsigned_uniform"],
                }
            )
        out["segments"][origin] = segs
        # time series of mean ET/EA/EP across tones
        mean_t = []
        for pi in range(t_mid.size):
            m = ok[:, pi]
            mean_t.append(
                {
                    "t_rel_s": float(t_rel_s[pi]),
                    "progress": float((t_mid[pi] - start_ms) / max(end_ms - start_ms, 1e-9)),
                    "mean_ET": float(np.nanmean(pack["ET"][m, pi])) if np.any(m) else None,
                    "mean_EA": float(np.nanmean(pack["EA"][m, pi])) if np.any(m) else None,
                    "mean_EP": float(np.nanmean(pack["EP"][m, pi])) if np.any(m) else None,
                    "n_tone": int(m.sum()),
                    "time_ok": bool(pairs["pair_ok_time"][pi]),
                }
            )
        out.setdefault("series", {})[origin] = mean_t
    return out


def flatten_trial_rows(summaries: list[dict]) -> list[dict]:
    rows = []
    for s in summaries:
        for origin, od in s["origins"].items():
            row = {
                "trial_id": s["trial_id"],
                "file": s["file"],
                "task": s["task"],
                "gesture": s["gesture"],
                "stage": s["stage"],
                "repeat_index": s["repeat_index"],
                "duration_s": s["duration_s"],
                "origin": origin,
                "available": od.get("available"),
                "note": od.get("note"),
            }
            if od.get("available"):
                rot = od.get("rotation") or {}
                row.update(
                    {
                        "n_tone": od.get("n_tone"),
                        "n_pair_tone": od.get("n_pair_tone"),
                        "coverage_pair_tone": od.get("coverage_pair_tone"),
                        "ET_sum": od.get("ET_sum"),
                        "EA_sum": od.get("EA_sum"),
                        "EP_sum": od.get("EP_sum"),
                        "rA_uniform": od.get("rA_uniform"),
                        "rP_uniform": od.get("rP_uniform"),
                        "rA_energy": od.get("rA_energy"),
                        "rP_energy": od.get("rP_energy"),
                        "mean_ET_per_pair": od.get("mean_ET_per_pair"),
                        "mean_EA_per_pair": od.get("mean_EA_per_pair"),
                        "mean_EP_per_pair": od.get("mean_EP_per_pair"),
                        "signed_uniform": rot.get("signed_uniform"),
                        "unsigned_uniform": rot.get("unsigned_uniform"),
                        "unit_uniform": rot.get("unit_uniform"),
                        "n_tone_pos": rot.get("n_tone_pos"),
                        "n_tone_neg": rot.get("n_tone_neg"),
                        "sign_consistency": rot.get("sign_consistency"),
                        "majority_sign": rot.get("majority_sign"),
                        "n_dir_tone": rot.get("n_tone_valid"),
                    }
                )
            rows.append(row)
    return rows


def group_median(rows, gesture, origin, key):
    vals = [r.get(key) for r in rows if r["gesture"] == gesture and r["origin"] == origin and r.get("available") and r.get(key) is not None]
    return nanmedian(vals), iqr(vals), len(vals)


def plot_time_profiles(summaries, fig_dir: Path) -> list[str]:
    paths = []
    stage1 = ["单次伸出收回", "伸出停顿收回", "连续两次推拉"]
    for gesture in stage1:
        items = [s for s in summaries if s["gesture"] == gesture]
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex="col")
        for col, axis_name in enumerate(["t_rel_s", "progress"]):
            ax_e = axes[0, col]
            ax_r = axes[1, col]
            grid = np.linspace(0, 1, 21) if axis_name == "progress" else None
            ea_stack = []
            ep_stack = []
            for s in items:
                series = (s.get("series") or {}).get("H") or []
                if not series:
                    continue
                xs = [p[axis_name] for p in series]
                ea = [p["mean_EA"] if p["mean_EA"] is not None else np.nan for p in series]
                ep = [p["mean_EP"] if p["mean_EP"] is not None else np.nan for p in series]
                ax_e.plot(xs, ea, color="C0", alpha=0.35, lw=1)
                ax_r.plot(xs, ep, color="C1", alpha=0.35, lw=1)
                if axis_name == "progress":
                    ea_i = np.interp(grid, xs, ea, left=np.nan, right=np.nan)
                    ep_i = np.interp(grid, xs, ep, left=np.nan, right=np.nan)
                    ea_stack.append(ea_i)
                    ep_stack.append(ep_i)
            if axis_name == "progress" and ea_stack:
                ax_e.plot(grid, np.nanmedian(np.vstack(ea_stack), axis=0), color="C0", lw=2.2, label="径向项中位")
                ax_r.plot(grid, np.nanmedian(np.vstack(ep_stack), axis=0), color="C1", lw=2.2, label="角向项中位")
            ax_e.set_ylabel("径向项 EA 均值")
            ax_r.set_ylabel("角向项 EP 均值")
            ax_e.set_title(f"{gesture} · {'真实秒轴' if axis_name=='t_rel_s' else '归一化进度'} · 原点 H")
            ax_r.set_xlabel("动作内时间 / s" if axis_name == "t_rel_s" else "动作进度")
            ax_e.legend(["单次重复"], loc="upper right")
        fig.tight_layout()
        path = fig_dir / f"ipt_amp_phase_stage1_{gesture}_time.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path))
    return paths


def plot_direction(rows, fig_dir: Path) -> str:
    pairs = [("推", "拉"), ("左到右", "右到左")]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    for r, (a, b) in enumerate(pairs):
        for c, origin in enumerate(["H", "Z_file"]):
            ax = axes[r, c]
            data = []
            labels = []
            for g in (a, b):
                signed = [row["signed_uniform"] for row in rows if row["gesture"] == g and row["origin"] == origin and row.get("available") and row.get("signed_uniform") is not None]
                unsigned = [row["unsigned_uniform"] for row in rows if row["gesture"] == g and row["origin"] == origin and row.get("available") and row.get("unsigned_uniform") is not None]
                data.append(signed)
                labels.append(f"{g}\n有符号")
                data.append(unsigned)
                labels.append(f"{g}\n无符号")
            ax.boxplot(data, tick_labels=labels, showmeans=True)
            ax.axhline(0.0, color="0.5", lw=0.8)
            ax.set_title(f"{a} vs {b} · 原点 {origin}")
            ax.set_ylabel("旋向")
    fig.tight_layout()
    path = fig_dir / "ipt_amp_phase_stage2_signed_rotation.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_tone_heatmap(summaries, fig_dir: Path) -> str:
    gestures = []
    for s in summaries:
        if s["gesture"] not in gestures:
            gestures.append(s["gesture"])
    mat = np.full((len(gestures), len(TONES)), np.nan)
    for i, g in enumerate(gestures):
        stacks = []
        for s in summaries:
            if s["gesture"] != g:
                continue
            od = s["origins"].get("H") or {}
            if od.get("available"):
                stacks.append(od["rP_tone"][TONES])
        if stacks:
            mat[i] = np.nanmedian(np.vstack(stacks), axis=0)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="viridis")
    ax.set_yticks(range(len(gestures)))
    ax.set_yticklabels(gestures)
    ax.set_xticks(range(0, len(TONES), 4))
    ax.set_xticklabels([str(TONES[i]) for i in range(0, len(TONES), 4)])
    ax.set_xlabel("物理频点编号")
    ax.set_title("原点 H：各类动作角向占比 rP 的试次中位（逐 tone）")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="rP")
    fig.tight_layout()
    path = fig_dir / "ipt_amp_phase_tone_rP_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_origin_compare(rows, fig_dir: Path) -> str:
    gestures = []
    for r in rows:
        if r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    origins = ["H", "M", "Z_file"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(gestures))
    width = 0.25
    for i, origin in enumerate(origins):
        ra = [group_median(rows, g, origin, "rA_uniform")[0] or np.nan for g in gestures]
        et = [group_median(rows, g, origin, "mean_ET_per_pair")[0] or np.nan for g in gestures]
        axes[0].bar(x + (i - 1) * width, ra, width, label=origin)
        axes[1].bar(x + (i - 1) * width, et, width, label=origin)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(gestures, rotation=25, ha="right")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(gestures, rotation=25, ha="right")
    axes[0].set_ylabel("Uniform 径向占比 rA")
    axes[1].set_ylabel("每有效帧对平均 ET")
    axes[0].set_title("同试次跨原点径向占比")
    axes[1].set_title("同试次跨原点差分总量（应接近不变）")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    path = fig_dir / "ipt_amp_phase_origin_compare.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_self_check(identity_rows, unit, fig_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    residuals = [r["max_abs_residual"] for r in identity_rows if r.get("max_abs_residual") is not None]
    trans = [r["max_translation_residual"] for r in identity_rows if r.get("max_translation_residual") is not None]
    axes[0].hist(residuals, bins=20, color="C0")
    axes[0].set_title("分解残差 |ET-EA-EP| 最大值")
    axes[0].set_xlabel("残差")
    axes[1].hist(trans, bins=20, color="C1")
    axes[1].set_title("固定平移后 |ET_X - ET_H| 最大值")
    axes[1].set_xlabel("残差")
    fig.suptitle("恒等式与平移不变性自检" + (" · 单元检查通过" if unit.get("pass") else " · 单元检查失败"))
    fig.tight_layout()
    path = fig_dir / "ipt_amp_phase_self_check.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_duration_energy(rows, fig_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    gestures = []
    for r in rows:
        if r["origin"] == "H" and r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    for g in gestures:
        sub = [r for r in rows if r["gesture"] == g and r["origin"] == "H" and r.get("available")]
        axes[0].scatter([r["duration_s"] for r in sub], [r["ET_sum"] for r in sub], label=g)
        axes[1].scatter([r["duration_s"] for r in sub], [r["mean_ET_per_pair"] for r in sub], label=g)
    axes[0].set_xlabel("标记时长 / s")
    axes[0].set_ylabel("整段 ET 总和")
    axes[0].set_title("总能量随动作时长增加")
    axes[1].set_xlabel("标记时长 / s")
    axes[1].set_ylabel("每有效帧对平均 ET")
    axes[1].set_title("按帧对平均后的能量")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "ipt_amp_phase_duration_vs_energy.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def save_pairs_npz(path: Path, processed: list[dict]) -> None:
    trial_ids = []
    origins = []
    tones = []
    t_mid = []
    et = []
    ea = []
    ep = []
    delta = []
    energy_ok = []
    dir_ok = []
    for item in processed:
        trial = item["trial"]
        pairs = item["pairs"]
        for origin, pack in item["origins"].items():
            if not pack.get("available"):
                continue
            n_pair = pairs["i0"].size
            for pi in range(n_pair):
                for k in TONES:
                    if not pack["energy_ok"][k, pi]:
                        continue
                    trial_ids.append(trial["trial_id"])
                    origins.append(origin)
                    tones.append(int(k))
                    t_mid.append(float(pairs["t_mid_ms"][pi]))
                    et.append(float(pack["ET"][k, pi]))
                    ea.append(float(pack["EA"][k, pi]))
                    ep.append(float(pack["EP"][k, pi]))
                    delta.append(float(pack["delta"][k, pi]) if np.isfinite(pack["delta"][k, pi]) else np.nan)
                    energy_ok.append(True)
                    dir_ok.append(bool(pack["dir_ok"][k, pi]))
    np.savez_compressed(
        path,
        trial_id=np.asarray(trial_ids),
        origin=np.asarray(origins),
        tone=np.asarray(tones, dtype=np.int16),
        t_mid_ms=np.asarray(t_mid, dtype=np.float64),
        ET=np.asarray(et, dtype=np.float64),
        EA=np.asarray(ea, dtype=np.float64),
        EP=np.asarray(ep, dtype=np.float64),
        delta=np.asarray(delta, dtype=np.float64),
        energy_ok=np.asarray(energy_ok, dtype=bool),
        dir_ok=np.asarray(dir_ok, dtype=bool),
        note=np.asarray(
            [
                "Only energy-valid tone-pairs are stored.",
                "delta is principal adjacent angle; dir_ok requires nonzero ends and |delta|<0.9*pi.",
                "Z per-trial origin is absent because rest was not independently confirmed.",
            ]
        ),
    )


def main() -> None:
    setup_style()
    args = parse_args()
    dirs = ensure_output_dirs(ROOT)
    fig_dir = Path(dirs["figures_dir"])
    report_dir = Path(dirs["reports_dir"])
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    index = build_batch_index(config_path, ROOT)
    events_csv = write_events_csv(index, report_dir / EVENTS_CSV_NAME)
    print("events", index["summary"])
    print("wrote", events_csv)

    unit = run_unit_checks()
    print("unit_checks", unit["pass"])

    processed = []
    summaries = []
    identity_rows = []
    file_audits = []
    for audited in index["files"]:
        centers = centers_for_file(audited)
        file_audits.append(
            {
                "file": audited["file_spec"]["file"],
                "gesture": audited["file_spec"]["gesture"],
                "interval": audited["interval"],
                "revisit": {
                    k: audited["revisit"][k]
                    for k in ("coverage_median", "coverage_min", "revisit_median_ms", "revisit_p95_ms", "note")
                },
                "n_reset_frames": audited["n_reset_frames"],
                "n_valid_median": float(np.median(audited["raw"]["n_valid"])),
                "n_valid_min": int(np.min(audited["raw"]["n_valid"])),
                "z_file_role": audited.get("z_file_role"),
                "anomalies": audited["anomalies"],
            }
        )
        trial_map = {t["trial_id"]: t for t in audited["trials"]}
        for trial in audited["trials"]:
            item = process_trial(audited, trial, centers)
            processed.append(item)
            summaries.append(item["summary"])
            for origin, ident in item["summary"]["identity"].items():
                row = dict(ident)
                row.update({"trial_id": trial["trial_id"], "origin": origin, "gesture": trial["gesture"]})
                identity_rows.append(row)
            print(trial["trial_id"], trial["gesture"], "pairs", item["summary"]["n_pair_time_ok"])

    rows = flatten_trial_rows(summaries)
    trials_csv = report_dir / "ipt_amp_phase_trials.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()})
    # keep stable leading columns
    lead = [
        "trial_id",
        "file",
        "task",
        "gesture",
        "stage",
        "repeat_index",
        "duration_s",
        "origin",
        "available",
        "note",
    ]
    fieldnames = lead + [k for k in fieldnames if k not in lead]
    with trials_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pairs_path = report_dir / "ipt_amp_phase_pairs.npz"
    save_pairs_npz(pairs_path, processed)

    fig_paths = []
    fig_paths.extend(plot_time_profiles(summaries, fig_dir))
    fig_paths.append(plot_direction(rows, fig_dir))
    fig_paths.append(plot_tone_heatmap(summaries, fig_dir))
    fig_paths.append(plot_origin_compare(rows, fig_dir))
    fig_paths.append(plot_self_check(identity_rows, unit, fig_dir))
    fig_paths.append(plot_duration_energy(rows, fig_dir))

    identity_pass = all(r.get("pass", False) for r in identity_rows) and unit["pass"]
    amp_match = all(s.get("amp_control_match_H_EA", False) for s in summaries)

    # compact summaries for JSON: drop large arrays
    compact_trials = []
    for s in summaries:
        cs = {k: v for k, v in s.items() if k not in {"progress", "series"}}
        origins = {}
        for origin, od in s["origins"].items():
            origins[origin] = {k: v for k, v in od.items() if k not in {"rA_tone", "rP_tone", "ET_tone", "n_tone_pairs", "signed_tone"}}
        cs["origins"] = origins
        compact_trials.append(cs)

    gesture_table = []
    gestures = []
    for r in rows:
        if r["gesture"] not in gestures:
            gestures.append(r["gesture"])
    for g in gestures:
        for origin in ("H", "M", "Z_file", "Z_file_unraised"):
            ra, ra_iqr, n = group_median(rows, g, origin, "rA_uniform")
            rp, _, _ = group_median(rows, g, origin, "rP_uniform")
            et, et_iqr, _ = group_median(rows, g, origin, "mean_ET_per_pair")
            signed, signed_iqr, _ = group_median(rows, g, origin, "signed_uniform")
            unsigned, _, _ = group_median(rows, g, origin, "unsigned_uniform")
            dur, _, _ = group_median(rows, g, origin, "duration_s")
            if n == 0 and origin == "Z_file_unraised":
                continue
            gesture_table.append(
                {
                    "gesture": g,
                    "origin": origin,
                    "n": n,
                    "duration_median_s": dur,
                    "rA_uniform_median": ra,
                    "rA_uniform_iqr": ra_iqr,
                    "rP_uniform_median": rp,
                    "mean_ET_per_pair_median": et,
                    "mean_ET_per_pair_iqr": et_iqr,
                    "signed_median": signed,
                    "signed_iqr": signed_iqr,
                    "unsigned_median": unsigned,
                }
            )

    results = {
        "batch": index["summary"],
        "config": str(config_path),
        "command": "python notebooks/scripts/chFusion_ipt_amp_phase.py --config " + str(config_path),
        "unit_checks": unit,
        "identity_pass": identity_pass,
        "amp_control_match": amp_match,
        "Z_per_trial": {
            "available": False,
            "reason": "无逐次独立确认的动作前 0.5 s 静止；动作间含复位，空隙不能判静止",
        },
        "rest_evaluation": {
            "available": False,
            "reason": "文件静态段用于 Z_file 参考后，无独立同条件静止评价窗；禁止同段自评",
        },
        "direction_calibration": {
            "available": False,
            "reason": "无独立方向标定，只报告相对符号，不报告物理靠近/远离命中率",
        },
        "file_audits": file_audits,
        "gesture_table": gesture_table,
        "trials": compact_trials,
        "identity_rows": identity_rows,
        "figures": fig_paths,
        "outputs": {
            "events_csv": str(events_csv),
            "trials_csv": str(trials_csv),
            "pairs_npz": str(pairs_path),
        },
        "blocked": [
            "跨日/跨会话分类",
            "逐次原点 Z",
            "独立静止噪声比",
            "物理方向命中率",
        ],
    }
    out_json = report_dir / "ipt_amp_phase_results.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(results), handle, ensure_ascii=False, indent=2)
    print("identity_pass", identity_pass, "amp_match", amp_match)
    print("wrote", out_json)
    if not identity_pass:
        raise SystemExit("identity checks failed")


if __name__ == "__main__":
    main()
