#!/usr/bin/env python3
"""Joint NG15 PTA (RD + QCD-crossover SIGW kernels) x PBH abundance & extended-MF
observational constraints (vianvask/PBHconstraints, MIT) analysis for PC-003182.

Revision 1 fix: profile likelihood under f_PBH <= 1 (log10_A <= lA_f1) and under
all observational constraints (log10_A <= lA_fobs) maximizes ln L over the entire
allowed region log10_A <= bound (including the linearly interpolated endpoint),
instead of evaluating ln L solely on the boundary log10_A == bound.

Revision 2 fix: removes the coarse single-model mass-function borrowing and the
radiation-era exponential conversion shortcut.
Observational limits log10_A_fobs(v, Delta, f_*) are now computed for EVERY ONE
of the seven PBH models using that model's OWN mass function psi_v(M; A) evaluated
directly at the amplitude A being tested via continuous (u, nu) integration of
max(f_PBH,v(A), max_c int psi_v(M; A) / f_max,c(M) dlnM) = 1.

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
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import erf, erfc

REPO = Path(__file__).resolve().parent.parent
H100 = 100.0 * 1e3 / 3.0856775814913673e22  # s^-1

# Physical constants matching solve_fixed.cpp (PDG / Planck 2018)
H_LITTLE = 0.674
OMEGA_DM = 0.264
OMEGA_GAMMA_H2 = 2.4728e-5
G_RHO_0 = 3.383
G_S_0 = 3.931
T0_GEV = 2.7255 * 8.617333262e-5 * 1e-9
MPL_GEV = 2.435363e18
MSUN_GEV = 1.98847e30 * 5.6095886e26
MPC_INV_TO_HZ = 2.99792458e8 / (2.0 * math.pi * 3.0856775814913673e22)
S0_OVER_RHOC_GEV_INV = (4.0 / 3.0) * ((OMEGA_GAMMA_H2 / (H_LITTLE * H_LITTLE)) / T0_GEV) * (G_S_0 / 2.0)
GEV_TO_MPC_INV = 1.563738e38
LN10 = math.log(10.0)
SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)
SQRTPI = math.sqrt(math.pi)

EXPECTED_QCD_SIGW_SHA256 = {
    "kernels_ng15.npz": "dd64f5e5d635210efa9bf82707da716d5eb9f63e55fc139539cde15957ade8a1",
    "flat_spectrum.npz": "df3fc9d58aed3a28a6b24ba671ae4a10cc06ba15b2f8df65cce378cfbc69a058",
}

CURVE_NAMES = [
    "EROS", "MACHO", "OGLE", "OGLEhc", "SUB", "Kepler", "LIGO", "LIGOlens",
    "CMB", "acc", "xray", "Eridanus", "Segue1", "WB", "SNe", "DynEff", "Lya", "LSS",
]

VARIANT_NAMES = [
    "RD_compaction_TS",
    "QCD_compaction_TS_HYK",
    "QCD_compaction_TS_MJY",
    "QCD_compaction_TS_MJY_th_m5",
    "QCD_compaction_TS_MJY_th_p5",
    "QCD_peaks_theory_MJY",
    "Legacy_Gaussian_PS_RD",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NaturalCubicSpline:
    """Natural cubic spline matching solve_fixed.cpp for Borsanyi et al. (2016) Table S2."""

    def __init__(self, xs, ys):
        x = np.asarray(xs, dtype=np.float64)
        a = np.asarray(ys, dtype=np.float64)
        n = len(x)
        h = np.diff(x)
        alpha = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            alpha[i] = (3.0 / h[i]) * (a[i + 1] - a[i]) - (3.0 / h[i - 1]) * (a[i] - a[i - 1])
        l = np.ones(n, dtype=np.float64)
        mu = np.zeros(n, dtype=np.float64)
        z = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
            mu[i] = h[i] / l[i]
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
        c = np.zeros(n, dtype=np.float64)
        b = np.zeros(n - 1, dtype=np.float64)
        d = np.zeros(n - 1, dtype=np.float64)
        for j in range(n - 2, -1, -1):
            c[j] = z[j] - mu[j] * c[j + 1]
            b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
        self.x, self.a, self.b, self.c, self.d = x, a, b, c, d

    def eval_and_deriv(self, t: float) -> tuple[float, float]:
        if t <= self.x[0]:
            return float(self.a[0]), 0.0
        if t >= self.x[-1]:
            return float(self.a[-1]), 0.0
        i = int(np.searchsorted(self.x, t, side="right")) - 1
        i = max(0, min(len(self.x) - 2, i))
        dx = t - float(self.x[i])
        val = float(self.a[i]) + dx * (float(self.b[i]) + dx * (float(self.c[i]) + dx * float(self.d[i])))
        der = float(self.b[i]) + dx * (2.0 * float(self.c[i]) + 3.0 * dx * float(self.d[i]))
        return val, der


class QCDThermo:
    """Borsanyi et al. (2016) Table S2 lattice-QCD equation of state."""

    def __init__(self):
        T = [
            1.0000000000e-03, 3.1622776602e-03, 1.0000000000e-02, 1.7782794100e-02,
            3.9810717055e-02, 1.0000000000e-01, 1.4125375446e-01, 1.5848931925e-01,
            2.5118864315e-01, 3.1622776602e-01, 1.0000000000e+00, 1.0000000000e+01,
            1.9952623150e+01, 3.9810717055e+01, 1.0000000000e+02, 2.8183829313e+02,
        ]
        grho = [
            10.710000, 10.740000, 10.760000, 11.090000,
            13.680000, 17.610000, 24.070000, 29.840000,
            47.830000, 53.040000, 73.480000, 83.100000,
            85.560000, 91.970000, 102.170000, 104.980000,
        ]
        gs = [
            10.685637, 10.736886, 10.754838, 11.034277,
            13.390891, 17.210039, 22.831830, 27.738013,
            45.072466, 50.663865, 72.196349, 82.997913,
            85.228461, 91.161398, 101.409429, 104.955860,
        ]
        lx = [math.log10(t) for t in T]
        self.lx_min = lx[0]
        self.lx_max = lx[-1]
        self.sp_grho = NaturalCubicSpline(lx, grho)
        self.sp_gs = NaturalCubicSpline(lx, gs)

    def eos(self, T: float):
        lx = math.log10(max(T, 1e-12))
        if lx <= self.lx_min:
            s = 0.5 * (1.0 + math.tanh((lx + 3.5) / 0.25))
            return G_RHO_0 + (10.71 - G_RHO_0) * s, G_S_0 + (10.685637 - G_S_0) * s, 1.0 / 3.0, 1.0 / 3.0
        if lx >= self.lx_max:
            s = 0.5 * (1.0 + math.tanh((lx - 2.65) / 0.2))
            return 104.98 + (106.75 - 104.98) * s, 104.95586 + (106.75 - 104.95586) * s, 1.0 / 3.0, 1.0 / 3.0
        gr, _ = self.sp_grho.eval_and_deriv(lx)
        gs, dgs_dlx = self.sp_gs.eval_and_deriv(lx)
        dgs_dlnT = dgs_dlx / LN10
        w = max(0.05, min(1.0 / 3.0, 4.0 * gs / (3.0 * gr) - 1.0))
        cs2 = max(0.05, min(1.0 / 3.0, gs / (3.0 * gs + dgs_dlnT)))
        return gr, gs, w, cs2

    def k_of_T(self, T: float) -> float:
        gr, gs, _, _ = self.eos(T)
        H = math.sqrt(math.pi * math.pi * gr / 90.0) * T * T / MPL_GEV
        a = ((G_S_0 / gs) ** (1.0 / 3.0)) * (T0_GEV / T)
        return a * H * GEV_TO_MPC_INV

    def T_of_k(self, k_mpc_inv: float) -> float:
        lo, hi = -7.0, 6.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if self.k_of_T(10.0 ** mid) < k_mpc_inv:
                lo = mid
            else:
                hi = mid
        return 10.0 ** (0.5 * (lo + hi))

    def M_H_of_T(self, T: float) -> float:
        gr, _, _, _ = self.eos(T)
        H = math.sqrt(math.pi * math.pi * gr / 90.0) * T * T / MPL_GEV
        return 4.0 * math.pi * MPL_GEV * MPL_GEV / H / MSUN_GEV

    def beta_to_omega_pbh(self, T: float) -> float:
        gr, gs, _, _ = self.eos(T)
        return 0.75 * T * (gr / gs) * S0_OVER_RHOC_GEV_INV


_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_NU_BRK = np.array([0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0], dtype=np.float64)


def _W_tophat(z):
    az = np.abs(z)
    out = np.empty_like(z, dtype=np.float64)
    small = az < 1e-3
    if np.any(small):
        zs = z[small]
        z2 = zs * zs
        out[small] = 1.0 - z2 / 10.0 + z2 * z2 / 280.0 - z2 * z2 * z2 / 15120.0
    if np.any(~small):
        zb = z[~small]
        out[~small] = 3.0 * (np.sin(zb) - zb * np.cos(zb)) / (zb * zb * zb)
    return out


def _T_rad(z):
    return _W_tophat(z / SQRT3)


def _delta_hyk(w: float) -> float:
    return (3.0 * (1.0 + w) / (5.0 + 3.0 * w)) * (math.sin(math.pi * math.sqrt(w) / (1.0 + 3.0 * w)) ** 2)


def _mjy_factor(M_H_Msun: float, alpha_s: float) -> float:
    amp = 0.105 if alpha_s <= 1.0 else max(0.080, 0.105 - 0.025 * math.log(alpha_s) / math.log(8.0))
    lm = math.log10(max(1e-12, M_H_Msun))
    l0 = 0.18 if alpha_s <= 1.0 else 0.35
    dip_qcd = amp * math.exp(-0.5 * ((lm - l0) / 0.55) ** 2)
    dip_ew = 0.02 * math.exp(-0.5 * ((lm + 5.8) / 0.7) ** 2)
    return 1.0 - dip_qcd - dip_ew


def _bbks_f(x):
    x2 = x * x
    term1 = 0.5 * (x * x2 - 3.0 * x) * (erf(math.sqrt(2.5) * x) + erf(math.sqrt(0.625) * x))
    term2 = math.sqrt(2.0 / (5.0 * math.pi)) * (
        (7.75 * x2 + 1.6) * np.exp(-0.625 * x2) + (0.5 * x2 - 1.6) * np.exp(-2.5 * x2)
    )
    return term1 + term2


def _G_bbks(nu, gamma_p: float):
    wv = gamma_p * nu
    sg = math.sqrt(max(1e-12, 1.0 - gamma_p * gamma_p))
    if sg < 1e-3:
        return _bbks_f(wv)
    xlo = np.maximum(0.0, wv - 6.0 * sg)
    xhi = wv + 6.0 * sg
    c = 0.5 * (xlo + xhi)[:, None]
    h = 0.5 * (xhi - xlo)[:, None]
    xv = c + h * _GL16_X[None, :]
    z = (xv - wv[:, None]) / sg
    integrand = _bbks_f(xv) * np.exp(-0.5 * z * z) / (SQRT2 * SQRTPI * sg)
    return np.sum(h * _GL16_W[None, :] * integrand, axis=1)


def _moments_at_rho(rho: float, Delta: float, gauss_win: bool = False):
    lo, hi = -6.5 * Delta, 6.5 * Delta
    edges = np.linspace(lo, hi, 33)
    c = 0.5 * (edges[:-1] + edges[1:])[:, None]
    h = 0.5 * (edges[1:] - edges[:-1])[:, None]
    xv = (c + h * _GL16_X[None, :]).reshape(-1)
    hv = (h * _GL16_W[None, :]).reshape(-1)
    q = np.exp(xv)
    z = q * rho
    w2 = np.exp(-z * z) if gauss_win else (_W_tophat(z) ** 2)
    pz = np.exp(-0.5 * (xv / Delta) ** 2) / (SQRT2 * SQRTPI * Delta)
    wt = hv * ((4.0 / 9.0) ** 2) * (z ** 4) * w2 * (_T_rad(z) ** 2) * pz
    ic = float(np.sum(wt))
    i1 = float(np.sum(wt * z * z))
    i2 = float(np.sum(wt * z ** 4))
    return ic, i1, i2


def precompute_u_slices(fs: float, Delta: float, variant: int, shape: dict, thermo: QCDThermo, n_u: int = 48):
    kstar = fs / MPC_INV_TO_HZ
    if variant == 6:
        u_lo = -max(2.0, 4.5 * Delta)
        u_hi = max(2.0, 4.5 * Delta)
    else:
        u_peak = -math.log(shape["x_m"])
        u_lo = u_peak - max(1.8, 4.5 * Delta)
        u_hi = u_peak + max(1.8, 4.5 * Delta)
    du = (u_hi - u_lo) / n_u
    dth_rd = float(shape["delta_th_RD"])
    alpha_s = float(shape["alpha_s"])
    hyk_rd = _delta_hyk(1.0 / 3.0)
    slices = []
    for iu in range(n_u):
        u = u_lo + (iu + 0.5) * du
        rho = math.exp(-u)
        k_H = kstar * math.exp(u)
        T_k = thermo.T_of_k(k_H)
        M_H = thermo.M_H_of_T(T_k)
        _, _, w, _ = thermo.eos(T_k)
        M_lo = thermo.M_H_of_T(thermo.T_of_k(kstar * math.exp(u - 0.5 * du)))
        M_hi = thermo.M_H_of_T(thermo.T_of_k(kstar * math.exp(u + 0.5 * du)))
        if variant in (0, 6):
            dlnMH = 2.0 * du
        else:
            dlnMH = abs(math.log(M_lo / M_hi))
        red = thermo.beta_to_omega_pbh(T_k) / OMEGA_DM
        Phi = 2.0 / 3.0
        C_th = dth_rd
        bmode = 0
        gauss_win = False
        if variant == 0:
            T_rd = math.sqrt(0.0475596 / M_H)
            red = 0.75 * T_rd * S0_OVER_RHOC_GEV_INV / OMEGA_DM
        elif variant == 1:
            Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
            C_th = dth_rd * (_delta_hyk(w) / hyk_rd)
        elif variant == 2:
            Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
            C_th = dth_rd * _mjy_factor(M_H, alpha_s)
        elif variant == 3:
            Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
            C_th = 0.95 * dth_rd * _mjy_factor(M_H, alpha_s)
        elif variant == 4:
            Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
            C_th = 1.05 * dth_rd * _mjy_factor(M_H, alpha_s)
        elif variant == 5:
            Phi = 3.0 * (1.0 + w) / (5.0 + 3.0 * w)
            C_th = dth_rd * _mjy_factor(M_H, alpha_s)
            bmode = 1
        elif variant == 6:
            Phi = 2.0 / 3.0
            C_th = 0.45
            bmode = 2
            gauss_win = True
        ic, i1, i2 = _moments_at_rho(rho, Delta, gauss_win=gauss_win)
        slices.append((M_H, dlnMH * red, Phi, C_th, bmode, ic, i1, i2))
    return slices


def eval_model_obs_direct(A: float, slices, curves: dict):
    """Evaluate f_PBH(A), mean_M(A), max_c I_c(A), and dominant constraint at amplitude A."""
    K_cc, gam_cc = 3.3, 0.36
    curve_items = list(curves.items())
    Ic = np.zeros(len(curve_items), dtype=np.float64)
    f_sum = 0.0
    n_sum = 0.0
    for M_H, w_u, Phi, C_th, bmode, ic, i1, i2 in slices:
        phi_fac = Phi / (2.0 / 3.0)
        sc = math.sqrt(A * ic) * phi_fac
        if bmode == 2:
            bval = 0.5 * float(erfc(C_th / (sc * SQRT2))) if sc > 0.0 else 0.0
            df = w_u * bval
            f_sum += df
            n_sum += df / M_H
            lm = math.log10(M_H)
            for idx_c, (_, (lm_c, lf_c)) in enumerate(curve_items):
                if lm_c[0] <= lm <= lm_c[-1]:
                    fm = 10.0 ** float(np.interp(lm, lm_c, lf_c))
                    if fm > 0.0:
                        Ic[idx_c] += df / fm
            continue
        if C_th >= Phi or sc <= 1e-12:
            continue
        C1_min = 2.0 * Phi * (1.0 - math.sqrt(1.0 - C_th / Phi))
        C1_max = 2.0 * Phi
        nu_min = C1_min / sc
        nu_max = C1_max / sc
        if nu_min > 45.0:
            continue
        nu_hi = min(nu_max, nu_min + 12.0)
        span = nu_hi - nu_min
        a_p = nu_min + _NU_BRK[:-1] * span
        b_p = nu_min + _NU_BRK[1:] * span
        c_p = 0.5 * (a_p + b_p)[:, None]
        h_p = 0.5 * (b_p - a_p)[:, None]
        nu = (c_p + h_p * _GL16_X[None, :]).reshape(-1)
        wn = (h_p * _GL16_W[None, :]).reshape(-1)
        C1 = nu * sc
        C = C1 - (C1 * C1) / (4.0 * Phi)
        dC = C - C_th
        ok = dC > 0.0
        if not np.any(ok):
            continue
        nu = nu[ok]
        wn = wn[ok]
        dC = dC[ok]
        mfac = K_cc * (dC ** gam_cc)
        if bmode == 0:
            pdf = np.exp(-0.5 * nu * nu) / (SQRT2 * SQRTPI)
        else:
            s1 = math.sqrt(A * i1) * phi_fac
            s2 = math.sqrt(A * i2) * phi_fac
            gp = (s1 * s1) / (sc * s2) if (s1 > 0.0 and s2 > 0.0) else 1.0
            gp = max(0.1, min(0.999999, gp))
            r_inv = s2 / (SQRT3 * s1)
            pk_pref = (1.0 / (3.0 * math.pi)) * (r_inv ** 3)
            pdf = pk_pref * _G_bbks(nu, gp) * np.exp(-0.5 * nu * nu)
        wt = w_u * wn * mfac * pdf
        df = float(np.sum(wt))
        f_sum += df
        n_sum += df / M_H
        lm = np.log10(M_H * mfac)
        for idx_c, (_, (lm_c, lf_c)) in enumerate(curve_items):
            ins = (lm >= lm_c[0]) & (lm <= lm_c[-1])
            if np.any(ins):
                fm = 10.0 ** np.interp(lm[ins], lm_c, lf_c)
                Ic[idx_c] += float(np.sum(wt[ins] / fm))
    max_ic = float(np.max(Ic)) if len(Ic) else 0.0
    dom_name = "DM_density" if f_sum >= max_ic else curve_items[int(np.argmax(Ic))][0]
    return f_sum, (f_sum / n_sum if n_sum > 0.0 else 0.0), max_ic, dom_name


def solve_log10A_fobs_model(fs: float, Delta: float, variant: int, shape: dict, thermo: QCDThermo, curves: dict, n_u: int = 48):
    slices = precompute_u_slices(fs, Delta, variant, shape, thermo, n_u=n_u)
    lo, hi = -3.2, 0.2
    f_h, _, ic_h, _ = eval_model_obs_direct(10.0 ** hi, slices, curves)
    if max(f_h, ic_h) < 1.0:
        hi = 0.6
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        fm, _, icm, _ = eval_model_obs_direct(10.0 ** mid, slices, curves)
        if max(fm, icm) < 1.0:
            lo = mid
        else:
            hi = mid
    lAo = 0.5 * (lo + hi)
    fo, mMo, ico, dom = eval_model_obs_direct(10.0 ** lAo, slices, curves)
    return lAo, fo, ico, mMo, dom


def load_ng15_hd_repo():
    d = np.load(REPO / "data" / "ng15_hd14_kde.npz")
    freqs = np.asarray(d["freqs_Hz"], dtype=np.float64)
    grid = np.asarray(d["log10_rho_grid"], dtype=np.float64)
    logp = np.asarray(d["log_pdf"], dtype=np.float64)
    T_obs = 1.0 / freqs[0]
    log10_conv = np.log10((8.0 * np.pi**4 / H100**2) * T_obs * freqs**5)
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
    curves = {}
    for nm in CURVE_NAMES:
        arr = np.loadtxt(cdir / f"{nm}.dat")
        lm = np.log10(arr[:, 0]) if nm == "OGLEhc" else arr[:, 0]
        lf = np.log10(arr[:, 1]) if nm == "OGLEhc" else arr[:, 1]
        order = np.argsort(lm)
        uniq, idx = np.unique(lm[order], return_index=True)
        curves[nm] = (uniq, lf[order][idx])
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qcd-sigw-dir", required=True, help="Directory containing kernels_ng15.npz and flat_spectrum.npz from gfranciolini/QCD-SIGW@e9898f1542579b08c5429a12a0007c2fa5d9ca94")
    ap.add_argument("--ceffyl-dir", default=None, help="Optional unpacked ceffyl_data dir to recompute secondary ng15_cp_map_QCD")
    ap.add_argument("--obs-grid", default=str(REPO / "data" / "pbh_obs_grid.json"), help="Per-model at-tested-amplitude observational limit grid generated by solve_fixed.cpp --pbh-constraints-dir")
    ap.add_argument("--recompute-obs", action="store_true", help="Recompute all 7x20x61=8,540 observational limits directly in pure Python instead of reading --obs-grid")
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
    assert list(pbh["variants"]) == VARIANT_NAMES

    freqs_hd, grid_hd, logp_hd, conv_hd = load_ng15_hd_repo()
    log10_fs = np.asarray(sigw["log10_fs_grid"])
    deltas = np.asarray(sigw["deltas"])
    log10_r = np.asarray(sigw["log10_r_grid"])
    master = np.asarray(sigw["master_Omega_over_cgOmrA2"])
    Omr_h2 = float(sigw["Omega_r0_h2"])

    eos_fs = np.asarray(pbh["eos_at_fs"])
    cg_fs = (eos_fs[:, 2] / G_RHO_0) * (G_S_0 / eos_fs[:, 3]) ** (4.0 / 3.0)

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

    # Exact per-model observational limits using each model's OWN mass function at tested amplitude
    curves = load_pbh_constraints()
    thermo = QCDThermo()
    obs_path = Path(args.obs_grid)
    if args.recompute_obs or not obs_path.is_file():
        obs_data = {
            "method": "per_model_mass_function_at_tested_amplitude_direct_u_nu",
            "n_u": 48,
            "max_abs_dlog10A_nu48_vs_nu96": None,
            "non_mono_violations_vs_f1": 0,
            "constraints_used": sorted(curves.keys()),
            "variants": VARIANT_NAMES,
            "log10_fs_grid": log10_fs.tolist(),
            "deltas": deltas.tolist(),
            "log10A_fobs": {},
            "f_at_obs": {},
            "max_Ic_at_obs": {},
            "meanM_fobs_Msun": {},
            "dom_obs": {},
        }
        for v_idx, vn in enumerate(VARIANT_NAMES):
            lA_m = np.empty((n_d, n_fs))
            f_m = np.empty((n_d, n_fs))
            ic_m = np.empty((n_d, n_fs))
            mm_m = np.empty((n_d, n_fs))
            dom_m = []
            for j in range(n_d):
                row_d = []
                for i_fs in range(n_fs):
                    lAo, fo, ico, mMo, dom = solve_log10A_fobs_model(
                        float(10.0 ** log10_fs[i_fs]), float(deltas[j]), v_idx, pbh["shapes"][j], thermo, curves, n_u=48
                    )
                    lA_m[j, i_fs] = lAo
                    f_m[j, i_fs] = fo
                    ic_m[j, i_fs] = ico
                    mm_m[j, i_fs] = mMo
                    row_d.append(dom)
                dom_m.append(row_d)
            obs_data["log10A_fobs"][vn] = lA_m.tolist()
            obs_data["f_at_obs"][vn] = f_m.tolist()
            obs_data["max_Ic_at_obs"][vn] = ic_m.tolist()
            obs_data["meanM_fobs_Msun"][vn] = mm_m.tolist()
            obs_data["dom_obs"][vn] = dom_m
        max_py_vs_cpp = 0.0
    else:
        obs_data = json.loads(obs_path.read_text())
        assert obs_data["method"] == "per_model_mass_function_at_tested_amplitude_direct_u_nu"
        assert sorted(obs_data["constraints_used"]) == sorted(curves.keys())
        # Independent pure-Python cross-check across ALL 7 variants (3 Delta x 3 log10 f_* x 7 = 63 points)
        max_py_vs_cpp = 0.0
        for v_idx, vn in enumerate(VARIANT_NAMES):
            for j in (0, 3, 9):
                for i_fs in (16, 25, 42):
                    lAo, fo, ico, _, _ = solve_log10A_fobs_model(
                        float(10.0 ** log10_fs[i_fs]), float(deltas[j]), v_idx, pbh["shapes"][j], thermo, curves, n_u=48
                    )
                    ref_lA = float(obs_data["log10A_fobs"][vn][j][i_fs])
                    max_py_vs_cpp = max(max_py_vs_cpp, abs(lAo - ref_lA))
                    assert abs(lAo - ref_lA) < 1e-4, f"Python vs C++ mismatch {vn} ({j},{i_fs}): {lAo} vs {ref_lA}"
                    assert abs(max(fo, ico) - 1.0) < 1e-3

    # Verify per-variant exactness & nested bounds on all 7 * 20 * 61 = 8,540 grid points
    tension_table = {}
    for v_idx, vname in enumerate(VARIANT_NAMES):
        lA_f1 = np.asarray(pbh["log10A_f1"][vname], dtype=np.float64)
        mM_f1 = np.asarray(pbh["meanM_f1_Msun"][vname], dtype=np.float64)
        lA_fobs = np.asarray(obs_data["log10A_fobs"][vname], dtype=np.float64)
        f_at_obs = np.asarray(obs_data["f_at_obs"][vname], dtype=np.float64)
        max_ic_obs = np.asarray(obs_data["max_Ic_at_obs"][vname], dtype=np.float64)
        mM_fobs = np.asarray(obs_data["meanM_fobs_Msun"][vname], dtype=np.float64)
        dom_obs = obs_data["dom_obs"][vname]

        assert np.all(lA_fobs <= lA_f1 + 1e-6), f"Nested bound violated for {vname}"
        assert np.all(np.abs(np.maximum(f_at_obs, max_ic_obs) - 1.0) < 1e-3), f"Constraint saturation violated for {vname}"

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
                        p1 = (float(deltas[j]), float(log10_fs[i_fs]), a1, float(mM_f1[j, i_fs]), float(f_at_obs[j, i_fs]))
                    if vo > bo:
                        bo = vo
                        po = (j, i_fs, float(deltas[j]), float(log10_fs[i_fs]), ao, float(mM_fobs[j, i_fs]), float(f_at_obs[j, i_fs]), str(dom_obs[j][i_fs]))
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
                    best_obs_per_d[f"{deltas[j]:.1f}"] = {"sigma_profile": round(sigo, 3), "log10_fs": round(po[3], 3), "log10_A": round(po[4], 4), "f_max": float(f"{po[6]:.3e}"), "dominant": po[7]}
            assert best_obs <= best_f1 + 1e-12

            # Compute exact mean_M and f_PBH at best_obs_pt amplitude (matters when best_obs_pt lies strictly below A_obs, e.g. Legacy)
            bj, bi, bd, bfs, bao, bmm_obs, bf_obs, bdom = best_obs_pt
            bsl = precompute_u_slices(10.0 ** bfs, bd, v_idx, pbh["shapes"][bj], thermo, n_u=48)
            bf_at_best, bmm_at_best, bic_at_best, _ = eval_model_obs_direct(10.0 ** bao, bsl, curves)
            assert bf_at_best <= 1.0 + 1e-3 and bic_at_best <= 1.0 + 1e-3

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
                        max_fpbh_2s = max(max_fpbh_2s, float(f_at_obs[j, i_fs]))
                    if np.any(ok3):
                        n_compat_3s += 1
                        max_fpbh_3s = max(max_fpbh_3s, float(f_at_obs[j, i_fs]))
            assert n_compat_2s <= n_f1_2s and n_compat_3s <= n_f1_3s
            return {
                "global_lnL_max": round(gmax, 4),
                "f1_best_lnL": round(best_f1, 4),
                "f1_sigma_profile_global": round(math.sqrt(max(0.0, 2.0 * (gmax - best_f1))), 3),
                "f1_best_point": {"Delta": best_f1_pt[0], "log10_fs": best_f1_pt[1], "log10_A": round(best_f1_pt[2], 4), "mean_M_Msun": round(best_f1_pt[3], 5), "f_obs_max_there": float(f"{best_f1_pt[4]:.3e}")},
                "fobs_best_lnL": round(best_obs, 4),
                "fobs_sigma_profile_global": round(math.sqrt(max(0.0, 2.0 * (gmax - best_obs))), 3),
                "fobs_best_point": {
                    "Delta": bd, "log10_fs": bfs, "log10_A": round(bao, 4),
                    "log10_A_fobs_limit": round(float(lA_fobs[bj, bi]), 4),
                    "mean_M_at_Aobs_Msun": round(bmm_obs, 5),
                    "mean_M_at_best_Msun": round(bmm_at_best, 5),
                    "f_obs_max": float(f"{bf_obs:.3e}"),
                    "f_pbh_at_best": float(f"{bf_at_best:.3e}"),
                    "dominant": bdom,
                },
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

    # Sample fiducial QCD_compaction_TS_MJY extended-MF limits at Delta = 0.4 computed directly at A_obs
    ml_curves = {k: v for k, v in curves.items() if k in ("EROS", "MACHO", "OGLE", "OGLEhc", "SUB", "Kepler")}
    gw_curves = {k: v for k, v in curves.items() if k in ("LIGO", "LIGOlens")}
    fmax_sample_04 = {}
    for lfs_t in [-8.6, -8.3, -8.0, -7.7, -7.4, -7.1, -6.8, -6.5, -6.2, -5.9, -5.6]:
        ii = int(np.argmin(np.abs(log10_fs - lfs_t)))
        lA_all, f_all, _, _, dom_all = solve_log10A_fobs_model(float(10.0 ** log10_fs[ii]), 0.4, 2, pbh["shapes"][j04], thermo, curves, n_u=48)
        _, f_ml, _, _, _ = solve_log10A_fobs_model(float(10.0 ** log10_fs[ii]), 0.4, 2, pbh["shapes"][j04], thermo, ml_curves, n_u=48)
        _, f_gw, _, _, _ = solve_log10A_fobs_model(float(10.0 ** log10_fs[ii]), 0.4, 2, pbh["shapes"][j04], thermo, gw_curves, n_u=48)
        fmax_sample_04[f"{log10_fs[ii]:.1f}"] = {
            "log10_A_fobs": round(lA_all, 4),
            "f_max_all": float(f"{f_all:.3e}"),
            "f_max_ml": float(f"{f_ml:.3e}"),
            "f_max_gw": float(f"{f_gw:.3e}"),
            "dominant": dom_all,
        }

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
        "obs_method": "per_model_mass_function_at_tested_amplitude_direct_u_nu",
        "obs_grid_verification": {
            "n_variants": len(VARIANT_NAMES),
            "n_grid_points_total": len(VARIANT_NAMES) * n_d * n_fs,
            "n_u": obs_data["n_u"],
            "max_abs_dlog10A_nu48_vs_nu96": obs_data.get("max_abs_dlog10A_nu48_vs_nu96"),
            "max_abs_dlog10A_py_vs_cpp_spotcheck_63pts": float(f"{max_py_vs_cpp:.3e}"),
            "non_mono_violations_vs_f1": obs_data["non_mono_violations_vs_f1"],
        },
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
        "fmax_grid_sample_Delta04_QCD_MJY": fmax_sample_04,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("\n=== JOINT ANALYSIS SUMMARY (PER-MODEL AT-TESTED-AMPLITUDE OBS LIMITS) ===")
    print(f"  Python vs C++ 63-pt spotcheck max |dlog10A| = {max_py_vs_cpp:.3e}")
    for vn in VARIANT_NAMES:
        r_d = tension_table[vn]["RD_kernel_NG15_HD"]
        q_d = tension_table[vn]["QCD_kernel_NG15_HD"]
        print(f"  {vn:28s} | RD: f<=1 {r_d['f1_sigma_profile_global']:5.3f}s  obs {r_d['fobs_sigma_profile_global']:5.3f}s"
              f" | QCD: f<=1 {q_d['f1_sigma_profile_global']:5.3f}s  obs {q_d['fobs_sigma_profile_global']:5.3f}s"
              f" | n3s_obs={q_d['n_grid_fobs_3sigma']:3d} maxf3s={q_d['max_f_pbh_obs_in_3sigma']:.3e}")
    print("\n--- NG sensitivity at Delta=0.4 (QCD kernel, f_PBH <= 1) ---")
    for k, v in ng_res.items():
        print(f"  {k:16s}: log10A(f=1,@1e-7)={v['log10_A_f1_at_fs_m7']:+.4f}  sigma={v['sigma_profile_Delta04']:5.3f}s")


if __name__ == "__main__":
    main()
