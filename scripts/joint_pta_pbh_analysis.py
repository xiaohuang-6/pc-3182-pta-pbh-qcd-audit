#!/usr/bin/env python3
"""Joint NG15 PTA (RD + QCD-crossover SIGW kernels) x PBH abundance & extended-MF
observational constraints (vianvask/PBHconstraints, MIT) analysis for PC-003182.

Revision 1 fix: profile likelihood under f_PBH <= 1 (log10_A <= lA_f1) and under
all observational constraints (log10_A <= lA_fobs) now MAXIMIZES ln L over the entire
allowed region log10_A <= bound (including the linearly interpolated endpoint),
instead of evaluating ln L solely on the boundary log10_A == bound.

External inputs required for QCD-crossover SIGW kernels (not bundled because
gfranciolini/QCD-SIGW carries LGPL-3.0 + extra conditions; no code is copied):
  git clone https://github.com/gfranciolini/QCD-SIGW.git
  git -C QCD-SIGW checkout e9898f1542579b08c5429a12a0007c2fa5d9ca94
  # Pass --qcd-sigw-dir QCD-SIGW/data (verifies SHA-256 of both .npz tables)

Zero cluster paths; SPDX-License-Identifier: Apache-2.0.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

REPO = Path(__file__).resolve().parent.parent
H100 = 100.0 * 1e3 / 3.0856775814913673e22  # s^-1

EXPECTED_QCD_SIGW_SHA256 = {
    "kernels_ng15.npz": "dd64f5e5d635210efa9bf82707da716d5eb9f63e55fc139539cde15957ade8a1",
    "flat_spectrum.npz": "df3fc9d58aed3a28a6b24ba671ae4a10cc06ba15b2f8df65cce378cfbc69a058",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ng15_hd_repo():
    d = np.load(REPO / "data" / "ng15_hd14_kde.npz")
    freqs = np.asarray(d["freqs_Hz"], dtype=np.float64)
    grid = np.asarray(d["log10_rho_grid"], dtype=np.float64)
    logp = np.asarray(d["log_pdf"], dtype=np.float64)
    T_obs = 1.0 / freqs[0]
    log10_conv = np.log10((8.0 * np.pi**4 / H100**2) * T_obs * freqs**5)
    # Use trapezoid rule on grid because log10_rho_grid has a non-uniform first step (g[1]-g[0] = 0.0045 vs 0.005)
    norm = np.array([np.log(np.trapezoid(np.exp(lp - lp.max()), x=grid)) + lp.max() for lp in logp])
    return freqs, grid, logp - norm[:, None], log10_conv


def load_ng15_ceffyl(subdir: Path):
    freqs = np.load(subdir / "freqs.npy")[:14]
    grid = np.load(subdir / "log10rhogrid.npy")
    logp = np.load(subdir / "density.npy")[0, :14, :]
    T_obs = 1.0 / freqs[0]
    log10_conv = np.log10((8.0 * np.pi**4 / H100**2) * T_obs * freqs**5)
    norm = np.array([np.log(np.trapezoid(np.exp(lp - lp.max()), x=grid)) + lp.max() for lp in logp])
    return freqs, grid, logp - norm[:, None], log10_conv


def eval_ng15_loglike(log10_omega_h2, grid, logp_norm, log10_conv):
    log10_rho = 0.5 * (log10_omega_h2 - log10_conv)
    ll = np.zeros(log10_omega_h2.shape[:-1], dtype=np.float64)
    g1 = float(grid[-1])
    for i in range(14):
        x = log10_rho[..., i]
        # np.interp handles non-uniform grids exactly and clamps x < grid[0] to edge density
        lp = np.interp(x, grid, logp_norm[i])
        lp = np.where(x > g1, -1e6, lp)
        ll += lp
    return ll


def profile_max_leq(log10_A: np.ndarray, ll_1d: np.ndarray, lA_ub: float) -> tuple[float, float]:
    """Return (max ln L, argmax log10_A) over log10_A <= lA_ub on the grid + boundary."""
    if lA_ub <= float(log10_A[0]):
        return float(ll_1d[0]), float(log10_A[0])
    if lA_ub >= float(log10_A[-1]):
        idx = int(np.argmax(ll_1d))
        return float(ll_1d[idx]), float(log10_A[idx])
    mask = log10_A <= lA_ub
    sub_ll = ll_1d[mask]
    sub_A = log10_A[mask]
    idx = int(np.argmax(sub_ll))
    best_ll = float(sub_ll[idx])
    best_A = float(sub_A[idx])
    bd_ll = float(np.interp(lA_ub, log10_A, ll_1d))
    if bd_ll > best_ll:
        return bd_ll, float(lA_ub)
    return best_ll, best_A


def compute_qcd_sigw_ng15_grid(qcd_sigw_dir: Path, log10_fs, deltas, cg_c_ng15, Omega_r0_h2):
    kn = np.load(qcd_sigw_dir / "kernels_ng15.npz")
    f_k = kn["f_Hz"]
    t_tab = kn["t"]
    s_tab = kn["s"]
    I2bar = kn["I2bar"]

    T, S = np.meshgrid(t_tab, s_tab, indexing="ij")
    u_ts = 0.5 * (T + S + 1.0)
    v_ts = 0.5 * (T - S + 1.0)
    W_ts = (T * (T + 2.0) * (1.0 - S * S) / (4.0 * u_ts * v_ts)) ** 2
    flat_vals = [float(4.0 * np.trapezoid(np.trapezoid(W_ts * I2bar[i], x=s_tab, axis=1), x=t_tab)) for i in range(14)]

    fs_ref = np.load(qcd_sigw_dir / "flat_spectrum.npz")
    f_ref = fs_ref["f_nHz"] * 1e-9
    cg_ref = fs_ref["om_sigw"] / (fs_ref["Ph_qcd"] / 24.0)
    cg_ref_at_ng = np.interp(np.log10(f_k), np.log10(f_ref), cg_ref)
    max_cg_diff = float(np.max(np.abs(cg_c_ng15 - cg_ref_at_ng) / cg_ref_at_ng))

    def trapw(x):
        w = np.empty_like(x)
        w[0] = 0.5 * (x[1] - x[0])
        w[-1] = 0.5 * (x[-1] - x[-2])
        w[1:-1] = 0.5 * (x[2:] - x[:-2])
        return w

    KW = (4.0 * W_ts[None, :, :] * I2bar * (trapw(t_tab)[:, None] * trapw(s_tab)[None, :])[None, :, :]).reshape(14, -1)
    ln_u = np.log(u_ts).reshape(-1)
    ln_v = np.log(v_ts).reshape(-1)

    n_d, n_fs = len(deltas), len(log10_fs)
    out = np.zeros((n_d, n_fs, 14), dtype=np.float64)
    for j, dv in enumerate(deltas):
        norm = 1.0 / (2.0 * math.pi * dv * dv)
        for i_fs, lfs in enumerate(log10_fs):
            fs = 10.0 ** lfs
            for i_f in range(14):
                lr = math.log(f_k[i_f] / fs)
                lu = (lr + ln_u) / dv
                lv = (lr + ln_v) / dv
                arg = -0.5 * (lu * lu + lv * lv)
                pz2 = np.where(arg > -80.0, np.exp(np.maximum(arg, -80.0)) * norm, 0.0)
                Ph_xc2 = float(KW[i_f] @ pz2)
                out[j, i_fs, i_f] = (Omega_r0_h2 / 24.0) * cg_c_ng15[i_f] * Ph_xc2
    return out, flat_vals, max_cg_diff


def load_pbh_constraints():
    cdir = REPO / "data" / "pbh_constraints"
    names = ["EROS", "MACHO", "OGLE", "OGLEhc", "SUB", "Kepler", "LIGO", "LIGOlens",
             "CMB", "acc", "xray", "Eridanus", "Segue1", "WB", "SNe", "DynEff", "Lya", "LSS"]
    curves = {}
    for nm in names:
        arr = np.loadtxt(cdir / f"{nm}.dat")
        lm = np.log10(arr[:, 0]) if nm == "OGLEhc" else arr[:, 0]
        lf = np.log10(arr[:, 1]) if nm == "OGLEhc" else arr[:, 1]
        order = np.argsort(lm)
        uniq, idx = np.unique(lm[order], return_index=True)
        curves[nm] = (uniq, lf[order][idx])
    return curves


def eval_extended_constraint(log10_M_bins, psi_norm_f1, curves):
    dlnM = (log10_M_bins[1] - log10_M_bins[0]) * math.log(10.0)
    s = float(np.sum(psi_norm_f1) * dlnM)
    if s <= 0.0:
        return 1.0, "none", {}
    psi = psi_norm_f1 / s
    per_c = {}
    best_f = 1.0
    best_nm = "DM_density"
    for nm, (lm_c, lf_c) in curves.items():
        inside = (log10_M_bins >= lm_c[0]) & (log10_M_bins <= lm_c[-1])
        if not np.any(inside):
            continue
        fmax_m = 10.0 ** np.interp(log10_M_bins[inside], lm_c, lf_c)
        Ic = float(np.sum(psi[inside] / fmax_m) * dlnM)
        if Ic > 0:
            flim = min(10.0, 1.0 / Ic)
            per_c[nm] = flim
            if flim < best_f:
                best_f = flim
                best_nm = nm
    return min(1.0, best_f), best_nm, per_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qcd-sigw-dir", required=True, help="Directory containing kernels_ng15.npz and flat_spectrum.npz from gfranciolini/QCD-SIGW@e9898f1542579b08c5429a12a0007c2fa5d9ca94")
    ap.add_argument("--ceffyl-dir", default=None, help="Optional unpacked ceffyl_data dir to recompute secondary ng15_cp_map_QCD")
    ap.add_argument("--out", default=str(REPO / "data" / "joint_analysis.json"))
    args = ap.parse_args()

    qcd_dir = Path(args.qcd_sigw_dir)
    verified_ext = {}
    for fn, exp_sha in EXPECTED_QCD_SIGW_SHA256.items():
        p = qcd_dir / fn
        assert p.is_file(), f"Missing external kernel table: {p}"
        got = sha256_file(p)
        assert got == exp_sha, f"SHA-256 mismatch on {fn}: {got} != {exp_sha}"
        verified_ext[fn] = got

    sigw = json.loads((REPO / "data" / "sigw_rd_master.json").read_text())
    pbh = json.loads((REPO / "data" / "pbh_grid.json").read_text())
    mf = json.loads((REPO / "data" / "pbh_mf_grid.json").read_text())

    freqs_hd, grid_hd, logp_hd, conv_hd = load_ng15_hd_repo()
    log10_fs = np.asarray(sigw["log10_fs_grid"])
    deltas = np.asarray(sigw["deltas"])
    log10_r = np.asarray(sigw["log10_r_grid"])
    master = np.asarray(sigw["master_Omega_over_cgOmrA2"])
    cg_ng15 = np.asarray(sigw["cg_ng15"])
    Omr_h2 = float(sigw["Omega_r0_h2"])

    eos_fs = np.asarray(pbh["eos_at_fs"])
    g_rho_0, g_s_0 = 3.383, 3.931
    cg_fs = (eos_fs[:, 2] / g_rho_0) * (g_s_0 / eos_fs[:, 3]) ** (4.0 / 3.0)

    fs_ref = np.load(qcd_dir / "flat_spectrum.npz")
    f_ref = fs_ref["f_nHz"] * 1e-9
    cg_ref = fs_ref["om_sigw"] / (fs_ref["Ph_qcd"] / 24.0)
    kn_f = np.load(qcd_dir / "kernels_ng15.npz")["f_Hz"]
    cg_c_ng15 = np.interp(np.log10(kn_f), np.log10(f_ref), cg_ref)

    log_master = np.log10(np.maximum(master, 1e-300))
    interp_rd = RegularGridInterpolator((deltas, log10_r), log_master, bounds_error=False, fill_value=-300.0)
    n_d, n_fs = len(deltas), len(log10_fs)
    unit_rd = np.zeros((n_d, n_fs, 14), dtype=np.float64)
    for j, dv in enumerate(deltas):
        for i_fs, lfs in enumerate(log10_fs):
            pts = np.column_stack([np.full(14, dv), np.log10(freqs_hd) - lfs])
            unit_rd[j, i_fs, :] = (10.0 ** interp_rd(pts)) * Omr_h2 * cg_fs[i_fs]

    max_interp_err = 0.0
    for b in sigw["direct_ng15_benchmarks"]:
        i_fs = int(np.argmin(np.abs(log10_fs - b["log10_fs"])))
        j = int(np.argmin(np.abs(deltas - b["Delta"])))
        direct = np.asarray(b["val"]) * cg_fs[i_fs] * Omr_h2
        ok = direct > 1e-25
        max_interp_err = max(max_interp_err, float(np.max(np.abs(direct[ok] - unit_rd[j, i_fs][ok]) / direct[ok])))

    unit_qcd, qcd_flat_vals, max_cg_diff = compute_qcd_sigw_ng15_grid(qcd_dir, log10_fs, deltas, cg_c_ng15, Omr_h2)

    j04 = int(np.argmin(np.abs(deltas - 0.4)))
    qcd_rd_ratios = {}
    for lfs_t in [-8.0, -7.5, -7.0, -6.5]:
        i_fs = int(np.argmin(np.abs(log10_fs - lfs_t)))
        rat = unit_qcd[j04, i_fs] / np.maximum(unit_rd[j04, i_fs], 1e-300)
        qcd_rd_ratios[f"{lfs_t:.1f}"] = {"min": float(rat.min()), "max": float(rat.max()), "bin1": float(rat[0]), "bin14": float(rat[13])}

    log10_A = np.linspace(-2.6, -0.2, 121)
    n_A = len(log10_A)

    def eval_cube(unit_arr, grid, logp_norm, conv):
        ll = np.empty((n_d, n_fs, n_A), dtype=np.float64)
        for j in range(n_d):
            log_om = np.log10(np.maximum(unit_arr[j], 1e-300))[:, None, :] + 2.0 * log10_A[None, :, None]
            ll[j] = eval_ng15_loglike(log_om, grid, logp_norm, conv)
        return ll

    ll_rd_hd = eval_cube(unit_rd, grid_hd, logp_hd, conv_hd)
    ll_qcd_hd = eval_cube(unit_qcd, grid_hd, logp_hd, conv_hd)

    cp_map = None
    if args.ceffyl_dir is not None:
        _, grid_cp, logp_cp, conv_cp = load_ng15_ceffyl(Path(args.ceffyl_dir) / "30f_fs{cp}_ceffyl")
        ll_qcd_cp = eval_cube(unit_qcd, grid_cp, logp_cp, conv_cp)
        idx = np.unravel_index(int(np.argmax(ll_qcd_cp)), ll_qcd_cp.shape)
        cp_map = {"lnL_max": float(ll_qcd_cp[idx]), "Delta": float(deltas[idx[0]]), "log10_fs": float(log10_fs[idx[1]]), "log10_A": float(log10_A[idx[2]])}

    def map_info(ll):
        idx = np.unravel_index(int(np.argmax(ll)), ll.shape)
        return {"lnL_max": float(ll[idx]), "Delta": float(deltas[idx[0]]), "log10_fs": float(log10_fs[idx[1]]), "log10_A": float(log10_A[idx[2]])}

    qcd_shifts = {}
    for dv_t in [0.2, 0.4, 0.7, 1.0, 1.5, 2.0]:
        j = int(np.argmin(np.abs(deltas - dv_t)))

        def post_stats(ll2):
            p = np.exp(ll2 - ll2.max())
            p /= p.sum()
            m_fs = float(np.sum(p.sum(axis=1) * log10_fs))
            m_A = float(np.sum(p.sum(axis=0) * log10_A))
            s_fs = float(np.sqrt(np.sum(p.sum(axis=1) * (log10_fs - m_fs) ** 2)))
            s_A = float(np.sqrt(np.sum(p.sum(axis=0) * (log10_A - m_A) ** 2)))
            return m_fs, s_fs, m_A, s_A

        r_fs, r_sfs, r_A, r_sA = post_stats(ll_rd_hd[j])
        q_fs, q_sfs, q_A, q_sA = post_stats(ll_qcd_hd[j])
        qcd_shifts[f"{dv_t:.1f}"] = {
            "RD_log10_fs": round(r_fs, 4), "RD_log10_fs_std": round(r_sfs, 4),
            "RD_log10_A": round(r_A, 4), "RD_log10_A_std": round(r_sA, 4),
            "QCD_log10_fs": round(q_fs, 4), "QCD_log10_fs_std": round(q_sfs, 4),
            "QCD_log10_A": round(q_A, 4), "QCD_log10_A_std": round(q_sA, 4),
            "dlog10_fs": round(q_fs - r_fs, 4), "dlog10_A": round(q_A - r_A, 4),
            "d_lnL_max": round(float(ll_qcd_hd[j].max() - ll_rd_hd[j].max()), 4),
        }

    curves = load_pbh_constraints()
    lm_bins = np.asarray(mf["log10_M_bins"])
    fs_sub = np.asarray(mf["log10_fs_sub"])
    d_sub = np.asarray(mf["deltas_sub"])
    psi_sub = np.asarray(mf["psi_norm_f1"])

    log10_fmax_sub = np.zeros((len(d_sub), len(fs_sub)), dtype=np.float64)
    log10_fmax_ml = np.zeros_like(log10_fmax_sub)
    log10_fmax_gw = np.zeros_like(log10_fmax_sub)
    ml_curves = {k: v for k, v in curves.items() if k in ("EROS", "MACHO", "OGLE", "OGLEhc", "SUB", "Kepler")}
    gw_curves = {k: v for k, v in curves.items() if k in ("LIGO", "LIGOlens")}
    dom_constraint = []
    for jj in range(len(d_sub)):
        row_dom = []
        for ii in range(len(fs_sub)):
            fm_all, nm_all, _ = eval_extended_constraint(lm_bins, psi_sub[jj, ii], curves)
            fm_ml, _, _ = eval_extended_constraint(lm_bins, psi_sub[jj, ii], ml_curves)
            fm_gw, _, _ = eval_extended_constraint(lm_bins, psi_sub[jj, ii], gw_curves)
            log10_fmax_sub[jj, ii] = math.log10(max(fm_all, 1e-12))
            log10_fmax_ml[jj, ii] = math.log10(max(fm_ml, 1e-12))
            log10_fmax_gw[jj, ii] = math.log10(max(fm_gw, 1e-12))
            row_dom.append(nm_all)
        dom_constraint.append(row_dom)

    interp_fmax = RegularGridInterpolator((d_sub, fs_sub), log10_fmax_sub, bounds_error=False, fill_value=None)
    D_full, FS_full = np.meshgrid(deltas, log10_fs, indexing="ij")
    log10_fmax_full = np.minimum(0.0, interp_fmax(np.stack([D_full, FS_full], axis=-1)))

    Phi_RD = 2.0 / 3.0

    def delta_lA_for_fmax(log10_fmax, j, i_fs, lA_f1):
        sh = pbh["shapes"][j]
        w = pbh["eos_at_fs"][i_fs][4]
        Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
        C_th = sh["delta_th_RD"]
        if C_th >= Phi or log10_fmax >= 0.0:
            return 0.0
        C1_min = 2.0 * Phi * (1.0 - math.sqrt(1.0 - C_th / Phi))
        ic_eff = sh["ic_unit"] * (Phi / Phi_RD) ** 2
        c = 0.5 * C1_min * C1_min / ic_eff
        A1 = 10.0 ** lA_f1
        invA = 1.0 / A1 - log10_fmax * math.log(10.0) / c
        return math.log10(1.0 / invA) - lA_f1

    tension_table = {}
    for vname in pbh["variants"]:
        lA_f1 = np.asarray(pbh["log10A_f1"][vname])
        mM_f1 = np.asarray(pbh["meanM_f1_Msun"][vname])
        lA_fobs = np.empty_like(lA_f1)
        for j in range(n_d):
            for i_fs in range(n_fs):
                lA_fobs[j, i_fs] = lA_f1[j, i_fs] + delta_lA_for_fmax(log10_fmax_full[j, i_fs], j, i_fs, lA_f1[j, i_fs])
                assert lA_fobs[j, i_fs] <= lA_f1[j, i_fs] + 1e-12, f"Nested bound violated for {vname} ({j},{i_fs})"

        def scan_ll(ll_cube):
            gmax = float(ll_cube.max())
            best_f1 = -1e9
            best_f1_pt = None
            best_obs = -1e9
            best_obs_pt = None
            best_f1_per_d = {}
            best_obs_per_d = {}
            for j in range(n_d):
                b1, p1 = -1e9, None
                bo, po = -1e9, None
                for i_fs in range(n_fs):
                    v1, a1 = profile_max_leq(log10_A, ll_cube[j, i_fs], float(lA_f1[j, i_fs]))
                    vo, ao = profile_max_leq(log10_A, ll_cube[j, i_fs], float(lA_fobs[j, i_fs]))
                    assert vo <= v1 + 1e-12, f"Profile monotonicity failed at ({j},{i_fs}): vo={vo} > v1={v1}"
                    if v1 > b1:
                        b1 = v1
                        p1 = (float(deltas[j]), float(log10_fs[i_fs]), a1, float(mM_f1[j, i_fs]), float(10.0 ** log10_fmax_full[j, i_fs]))
                    if vo > bo:
                        bo = vo
                        po = (float(deltas[j]), float(log10_fs[i_fs]), ao, float(mM_f1[j, i_fs]), float(10.0 ** log10_fmax_full[j, i_fs]))
                assert bo <= b1 + 1e-12
                if b1 > best_f1:
                    best_f1, best_f1_pt = b1, p1
                if bo > best_obs:
                    best_obs, best_obs_pt = bo, po
                if round(float(deltas[j]), 1) in (0.2, 0.4, 0.7, 1.0, 1.5, 2.0):
                    sig1 = math.sqrt(max(0.0, 2.0 * (float(ll_cube[j].max()) - b1)))
                    sigo = math.sqrt(max(0.0, 2.0 * (float(ll_cube[j].max()) - bo)))
                    assert sigo >= sig1 - 1e-12
                    best_f1_per_d[f"{deltas[j]:.1f}"] = {"sigma_profile": round(sig1, 3), "log10_fs": round(p1[1], 3), "log10_A": round(p1[2], 4), "mean_M": round(p1[3], 4)}
                    best_obs_per_d[f"{deltas[j]:.1f}"] = {"sigma_profile": round(sigo, 3), "log10_fs": round(po[1], 3), "log10_A": round(po[2], 4), "f_max": float(f"{po[4]:.3e}")}
            assert best_obs <= best_f1 + 1e-12

            max_fpbh_2s = max_fpbh_3s = 0.0
            n_compat_2s = n_compat_3s = n_f1_2s = n_f1_3s = 0
            for j in range(n_d):
                for i_fs in range(n_fs):
                    ok3 = (ll_cube[j, i_fs] >= gmax - 4.5) & (log10_A <= lA_fobs[j, i_fs])
                    ok2 = (ll_cube[j, i_fs] >= gmax - 2.0) & (log10_A <= lA_fobs[j, i_fs])
                    ok1_3 = (ll_cube[j, i_fs] >= gmax - 4.5) & (log10_A <= lA_f1[j, i_fs])
                    ok1_2 = (ll_cube[j, i_fs] >= gmax - 2.0) & (log10_A <= lA_f1[j, i_fs])
                    if np.any(ok1_2):
                        n_f1_2s += 1
                    if np.any(ok1_3):
                        n_f1_3s += 1
                    if np.any(ok2):
                        n_compat_2s += 1
                        max_fpbh_2s = max(max_fpbh_2s, float(10.0 ** log10_fmax_full[j, i_fs]))
                    if np.any(ok3):
                        n_compat_3s += 1
                        max_fpbh_3s = max(max_fpbh_3s, float(10.0 ** log10_fmax_full[j, i_fs]))
            assert n_compat_2s <= n_f1_2s and n_compat_3s <= n_f1_3s
            return {
                "global_lnL_max": round(gmax, 4),
                "f1_best_lnL": round(best_f1, 4),
                "f1_sigma_profile_global": round(math.sqrt(max(0.0, 2.0 * (gmax - best_f1))), 3),
                "f1_best_point": {"Delta": best_f1_pt[0], "log10_fs": best_f1_pt[1], "log10_A": round(best_f1_pt[2], 4), "mean_M_Msun": round(best_f1_pt[3], 5), "f_obs_max_there": float(f"{best_f1_pt[4]:.3e}")},
                "fobs_best_lnL": round(best_obs, 4),
                "fobs_sigma_profile_global": round(math.sqrt(max(0.0, 2.0 * (gmax - best_obs))), 3),
                "fobs_best_point": {"Delta": best_obs_pt[0], "log10_fs": best_obs_pt[1], "log10_A": round(best_obs_pt[2], 4), "mean_M_Msun": round(best_obs_pt[3], 5), "f_obs_max": float(f"{best_obs_pt[4]:.3e}")},
                "n_grid_f1_2sigma": n_f1_2s,
                "n_grid_f1_3sigma": n_f1_3s,
                "n_grid_fobs_2sigma": n_compat_2s,
                "n_grid_fobs_3sigma": n_compat_3s,
                "max_f_pbh_obs_in_2sigma": max_fpbh_2s,
                "max_f_pbh_obs_in_3sigma": max_fpbh_3s,
                "by_Delta_f1": best_f1_per_d,
                "by_Delta_fobs": best_obs_per_d,
            }

        tension_table[vname] = {"RD_kernel_NG15_HD": scan_ll(ll_rd_hd), "QCD_kernel_NG15_HD": scan_ll(ll_qcd_hd)}

    ng_res = {}
    ng_dat = pbh["ng_sensitivity_Delta04"]
    ng_fs = np.asarray(ng_dat["log10_fs"])
    gmax04 = float(ll_qcd_hd[j04].max())
    for key in ["Gaussian", "fNL_m1", "fNL_m2", "QIP_beta3", "Curvaton_rdec09"]:
        vals = np.asarray(ng_dat[key])
        best_l, best_pt = -1e9, None
        for k_i, lfs_v in enumerate(ng_fs):
            ii = int(np.argmin(np.abs(log10_fs - lfs_v)))
            lv, lA_opt = profile_max_leq(log10_A, ll_qcd_hd[j04, ii], float(vals[k_i]))
            if lv > best_l:
                best_l, best_pt = lv, (float(lfs_v), lA_opt)
        ng_res[key] = {
            "log10_A_f1_at_fs_m7": round(float(vals[2]), 4),
            "sigma_profile_Delta04": round(math.sqrt(max(0.0, 2.0 * (gmax04 - best_l))), 3),
            "best_log10_fs": best_pt[0],
            "best_log10_A": round(best_pt[1], 4),
        }

    result = {
        "pc": "PC-003182",
        "profile_method": "maximize_over_log10A_leq_bound",
        "external_sources": {
            "qcd_sigw_repo": "https://github.com/gfranciolini/QCD-SIGW",
            "qcd_sigw_commit": "e9898f1542579b08c5429a12a0007c2fa5d9ca94",
            "qcd_sigw_sha256": verified_ext,
            "ng15_hd14_kde_sha256": sha256_file(REPO / "data" / "ng15_hd14_kde.npz"),
            "pbh_constraints_repo": "https://github.com/vianvask/PBHconstraints",
            "pbh_constraints_commit": "1999f15033d45f3173acf41b78af61d27437cd75",
        },
        "rd_master_interp_max_rel_err": max_interp_err,
        "qcd_sigw_flat_check_min_max": [min(qcd_flat_vals), max(qcd_flat_vals)],
        "cg_c_ng15_used": [round(float(x), 6) for x in cg_c_ng15],
        "cg_fs_sample": {f"{log10_fs[i]:.1f}": round(float(cg_fs[i]), 5) for i in range(0, len(log10_fs), 10)},
        "cg_c_max_rel_diff_vs_ref": max_cg_diff,
        "ng15_hd_map_RD": map_info(ll_rd_hd),
        "ng15_hd_map_QCD": map_info(ll_qcd_hd),
        "ng15_cp_map_QCD": cp_map,
        "qcd_vs_rd_ratios_Delta04": qcd_rd_ratios,
        "qcd_vs_rd_posterior_shifts": qcd_shifts,
        "tension_table": tension_table,
        "ng_sensitivity_Delta04_QCD_kernel": ng_res,
        "constraints_used": sorted(curves.keys()),
        "fmax_grid_sample_Delta04": {
            f"{fs_sub[ii]:.1f}": {
                "f_max_all": float(f"{10.0**log10_fmax_sub[1, ii]:.3e}"),
                "f_max_ml": float(f"{10.0**log10_fmax_ml[1, ii]:.3e}"),
                "f_max_gw": float(f"{10.0**log10_fmax_gw[1, ii]:.3e}"),
                "dominant": dom_constraint[1][ii],
            }
            for ii in range(0, len(fs_sub), 3)
        },
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("\n=== JOINT ANALYSIS SUMMARY (CORRECTED MAXIMIZATION OVER log10_A <= bound) ===")
    for vn in pbh["variants"]:
        r_d = tension_table[vn]["RD_kernel_NG15_HD"]
        q_d = tension_table[vn]["QCD_kernel_NG15_HD"]
        print(f"  {vn:28s} | RD: f<=1 {r_d['f1_sigma_profile_global']:5.3f}s  obs {r_d['fobs_sigma_profile_global']:5.3f}s"
              f" | QCD: f<=1 {q_d['f1_sigma_profile_global']:5.3f}s  obs {q_d['fobs_sigma_profile_global']:5.3f}s"
              f" | n3s_obs={q_d['n_grid_fobs_3sigma']:3d} maxf3s={q_d['max_f_pbh_obs_in_3sigma']:.3e}")
    print("\n--- NG sensitivity at Delta=0.4 (QCD kernel) ---")
    for k, v in ng_res.items():
        print(f"  {k:16s}: log10A(f=1,@1e-7)={v['log10_A_f1_at_fs_m7']:+.4f}  sigma={v['sigma_profile_Delta04']:5.3f}s")


if __name__ == "__main__":
    main()
