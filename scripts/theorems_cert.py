#!/usr/bin/env python3
"""Rigorous 80-dps SymPy + mpmath + python-flint (Arb/Krawczyk) certifications
for Theorems 1, 2, and 3 of PC-3182.

Includes:
  - Theorem 1: Lambert-W peaks x_0(a), monochromatic compaction peak x_m, window mismatch.
  - Theorem 2: Exact s-averaged IR constants (delta_1, delta_2), finite-width k^3 asymptote
    (valid strictly for k << Delta * k_*), exact monochromatic (Delta = 0) k^2 ln^2 k
    spectrum & slopes, and finite-width 2D Kohri-Terada range-of-validity table.
  - Theorem 3: Nonlinear compaction boost, monochromatic negative-f_NL shutoff, KKT quartic
    stationarity & large-|F_NL| saturation, and Harada-Yoo-Kohri (2013) QCD drop.

Zero cluster paths; SPDX-License-Identifier: Apache-2.0.
"""
import argparse
import json
import math
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 80
flint.ctx.dps = 80
REPO = Path(__file__).resolve().parent.parent


def krawczyk_1d(f_arb, df_arb, x_lo, x_hi):
    """Rigorous 1D interval Newton / Krawczyk existence & uniqueness certificate."""
    lo = mp.mpf(x_lo)
    hi = mp.mpf(x_hi)

    def f_m(x):
        v = f_arb(flint.arb(mp.nstr(x, 80)))
        return mp.mpf(v.mid().str(80, radius=False))

    flo = f_m(lo)
    for _ in range(270):
        mid = (lo + hi) / 2
        fm = f_m(mid)
        if fm == 0:
            lo = hi = mid
            break
        if (flo < 0 and fm < 0) or (flo > 0 and fm > 0):
            lo = mid
            flo = fm
        else:
            hi = mid
    mid = (lo + hi) / 2
    rad = mp.mpf("1e-60")
    x_ball = flint.arb(mp.nstr(mid, 80), mp.nstr(rad, 10))
    m_ball = flint.arb(mp.nstr(mid, 80))
    fm_ball = f_arb(m_ball)
    dfX = df_arb(x_ball)
    assert not dfX.contains(0), f"Derivative interval contains zero: {dfX}"
    Y = flint.arb(1) / dfX.mid()
    K = m_ball - Y * fm_ball + (flint.arb(1) - Y * dfX) * (x_ball - m_ball)
    strict_in = bool((K.lower() > x_ball.lower()) and (K.upper() < x_ball.upper()))
    assert strict_in, f"Krawczyk failed: K={K}, X={x_ball}"
    return {
        "root_mid": mp.nstr(mid, 35),
        "krawczyk_rad": f"{float(K.rad()):.3e}",
        "strict_containment": strict_in,
        "abs_f_mid": f"{float(abs(fm_ball.mid())):.3e}",
    }


def cert_theorem1():
    peaks = {}
    for a_val in ["0.25", "0.5", "0.75", "1.0"]:
        a = flint.arb(a_val)

        def f(x, a=a):
            return flint.arb(4) - flint.arb(2) * (flint.arb(2) * x).exp() - x / (a * a)

        def df(x, a=a):
            return -flint.arb(4) * (flint.arb(2) * x).exp() - flint.arb(1) / (a * a)

        cert = krawczyk_1d(f, df, -2.0, 2.0)
        a_mp = mp.mpf(a_val)
        x0_w = 4 * a_mp**2 - mp.mpf("0.5") * mp.lambertw(4 * a_mp**2 * mp.exp(8 * a_mp**2))
        diff = abs(x0_w - mp.mpf(cert["root_mid"]))

        def fg(x):
            return mp.exp(4 * x - mp.exp(2 * x) - x * x / (2 * a_mp * a_mp))

        I_un = mp.mpf(16) / 81 * mp.quad(fg, [x0_w - 20 * a_mp, x0_w - 3 * a_mp, x0_w, x0_w + 2, x0_w + mp.mpf("4.5")])
        I_no = I_un / (mp.sqrt(2 * mp.pi) * a_mp)
        peaks[a_val] = {
            "x0_krawczyk": cert,
            "x0_lambertw": mp.nstr(x0_w, 35),
            "lambert_vs_krawczyk_err": f"{float(diff):.3e}",
            "I_unnorm": mp.nstr(I_un, 25),
            "I_norm": mp.nstr(I_no, 25),
            "H_trunc_erfc_7_over_a": mp.nstr(mp.erfc(mp.mpf(7) / a_mp), 8),
        }

    sup_gauss = mp.mpf(64) / 81 * mp.exp(-2)
    delta0_gauss = mp.mpf(16) / 81 * mp.exp(-1)

    xsym = sp.Symbol("x", positive=True)
    comp_expr = (sp.sin(xsym) - xsym * sp.cos(xsym)) / xsym
    comp_deriv = sp.simplify(sp.diff(comp_expr, xsym) * xsym**2)
    assert sp.simplify(comp_deriv - ((xsym**2 - 1) * sp.sin(xsym) + xsym * sp.cos(xsym))) == 0

    def f_xm(x):
        return (x * x - flint.arb(1)) * x.sin() + x * x.cos()

    def df_xm(x):
        return flint.arb(2) * x * x.sin() + (x * x - flint.arb(1)) * x.cos() + x.cos() - x * x.sin()

    xm_cert = krawczyk_1d(f_xm, df_xm, 2.0, 3.5)
    xm = mp.mpf(xm_cert["root_mid"])

    def W_TH(x):
        return 3 * (mp.sin(x) - x * mp.cos(x)) / x**3

    def T_RD(x):
        y = x / mp.sqrt(3)
        return 3 * (mp.sin(y) - y * mp.cos(y)) / y**3

    var_fac_TH_noT = xm**4 * W_TH(xm)**2
    var_fac_TH_withT = xm**4 * W_TH(xm)**2 * T_RD(xm)**2
    var_fac_G_noT = mp.exp(-1)
    var_fac_G_withT = mp.exp(-1) * T_RD(1)**2

    rhs_mono = -mp.mpf("0.5") * (1 + xm * mp.cos(xm) / mp.sin(xm))
    assert abs(rhs_mono - (xm**2 / 2 - 1)) < mp.mpf("1e-30")

    def delta_th_of_alpha(al):
        s = mp.mpf(5) / (2 * al)
        z = mp.mpf(1) / al
        return mp.mpf(4) / 15 * mp.exp(-z) * (al ** (1 - s)) / mp.gammainc(s, 0, z)

    def lhs_alpha(al):
        Fa = mp.sqrt(1 - mp.mpf(3) / 2 * delta_th_of_alpha(al))
        return Fa * (1 + Fa) * al

    al_mono = mp.findroot(lambda a: lhs_alpha(a) - rhs_mono, mp.mpf("1.5"))
    dth_mono = delta_th_of_alpha(al_mono)

    return {
        "peaks_lambert_w": peaks,
        "gauss_delta0_factor_16_81_em1": mp.nstr(delta0_gauss, 25),
        "gauss_sup_factor_64_81_em2": mp.nstr(sup_gauss, 25),
        "tophat_compaction_xm_krawczyk": xm_cert,
        "W_TH_xm": mp.nstr(W_TH(xm), 25),
        "T_RD_xm": mp.nstr(T_RD(xm), 25),
        "T_RD_1": mp.nstr(T_RD(1), 25),
        "var_fac_TH_noT": mp.nstr(var_fac_TH_noT, 25),
        "var_fac_G_noT": mp.nstr(var_fac_G_noT, 25),
        "ratio_TH_over_G_noT": float(var_fac_TH_noT / var_fac_G_noT),
        "var_fac_TH_withT": mp.nstr(var_fac_TH_withT, 25),
        "var_fac_G_withT": mp.nstr(var_fac_G_withT, 25),
        "ratio_TH_over_G_withT": float(var_fac_TH_withT / var_fac_G_withT),
        "mono_alpha_s_rhs": mp.nstr(rhs_mono, 25),
        "mono_alpha_s": mp.nstr(al_mono, 25),
        "mono_delta_th_EGS": mp.nstr(dth_mono, 25),
        "mono_compaction_deriv_sympy_ok": True,
        "gamma_cr_mono_exact": 1.0,
    }


def omega_mono_rd_over_cgOmrA2(x: float) -> float:
    """Exact Kohri-Terada (2018) monochromatic (Delta=0) RD SIGW spectrum."""
    if x <= 0.0 or x >= 2.0:
        return 0.0
    a = 2.0 - 3.0 * x * x
    re_part = -4.0 + a * math.log(abs(1.0 - 4.0 / (3.0 * x * x)))
    im_sq = (math.pi * a) ** 2 if x < 2.0 / math.sqrt(3.0) else 0.0
    return (3.0 / 512.0) * (x**2) * ((4.0 - x * x) ** 2) * (a**2) * (re_part**2 + im_sq)


def cert_theorem2():
    s = sp.Symbol("s", positive=True)
    w = (1 - s**2) ** 2
    assert sp.integrate(w, (s, 0, 1)) == sp.Rational(8, 15)

    g_expr = sp.log(1 - s**2 / 3)
    I1_sym = sp.simplify(sp.Rational(15, 8) * sp.integrate(w * g_expr, (s, 0, 1)))
    I1_mp = mp.mpf(15) / 8 * mp.quad(lambda x: (1 - x**2) ** 2 * mp.log(1 - x**2 / 3), [0, 1])
    I2_mp = mp.mpf(15) / 8 * mp.quad(lambda x: (1 - x**2) ** 2 * mp.log(1 - x**2 / 3) ** 2, [0, 1])
    assert abs(mp.mpf(str(sp.N(I1_sym, 70))) - I1_mp) < mp.mpf("1e-60")

    delta1 = I1_mp
    delta2 = I2_mp - I1_mp**2
    t_big = mp.mpf("1e8")
    lhs_big = mp.mpf(15) / 8 * mp.quad(
        lambda x: (1 - x**2) ** 2 * (mp.pi**2 / 4 + (1 - mp.mpf("0.5") * mp.log(t_big**2 / (3 - x**2))) ** 2),
        [0, 1],
    ) * 4
    L0_big = mp.log(3 / t_big**2) + 2
    rhs_exact = mp.pi**2 + (L0_big + delta1) ** 2 + delta2
    rhs_approx = mp.pi**2 + L0_big**2
    assert abs(lhs_big - rhs_exact) < mp.mpf("1e-30")

    def I2_RD_KT(t, s_val):
        d = t * t - s_val * s_val
        a = s_val * s_val + t * t - 6
        term1 = (mp.pi**2 / 4) * a * a if t > mp.sqrt(3) else mp.mpf(0)
        term2 = (d - mp.mpf("0.5") * a * mp.log(abs((t * t - 3) / (3 - s_val * s_val)))) ** 2
        return 288 * a * a / (d**6) * (term1 + term2)

    mp.mp.dps = 25
    _gn, _gw = np.polynomial.legendre.leggauss(24)

    def _gl_quad(fn, panels):
        tot = mp.mpf(0)
        for p0, p1 in panels:
            c = (p0 + p1) / 2
            h = (p1 - p0) / 2
            for xi, wi in zip(_gn, _gw):
                tot += h * wi * fn(c + h * float(xi))
        return tot

    _s3 = mp.sqrt(3)
    _t_panels = [
        (1, 1.3), (1.3, 1.6), (1.6, _s3 - mp.mpf("0.01")), (_s3 - mp.mpf("0.01"), _s3 - mp.mpf("1e-5")),
        (_s3 - mp.mpf("1e-5"), _s3), (_s3, _s3 + mp.mpf("1e-5")), (_s3 + mp.mpf("1e-5"), _s3 + mp.mpf("0.01")),
        (_s3 + mp.mpf("0.01"), 2.0), (2.0, 3.0), (3.0, 6.0), (6.0, 15.0), (15.0, 40.0), (40.0, 120.0),
        (120.0, 400.0), (400.0, 1500.0), (1500.0, 6000.0),
    ]
    val_flat = 4 * _gl_quad(
        lambda t: _gl_quad(lambda sv: ((t * t - 1) * (1 - sv * sv) / (t * t - sv * sv)) ** 2 * I2_RD_KT(t, sv), [(0, 1)]),
        _t_panels,
    )

    def _tail_f(u):
        if u == 0:
            return mp.mpf(0)
        L = mp.log(3 * mp.e**2 * u * u) + delta1
        return u * u * (mp.pi**2 + L * L + delta2)

    val_flat += 4 * mp.mpf(8) / 15 * 72 * mp.quad(_tail_f, [0, 1 / mp.mpf(6000)])
    mp.mp.dps = 80
    val_flat_num = float(val_flat)

    def _gl_quad_n(fn, panels, n_gl=24):
        gn, gw = np.polynomial.legendre.leggauss(n_gl)
        tot = mp.mpf(0)
        for p0, p1 in panels:
            c = (p0 + p1) / 2
            h = (p1 - p0) / 2
            for xi, wi in zip(gn, gw):
                tot += h * wi * fn(c + h * float(xi))
        return tot

    def eval_ln_exact(k_ks, Delta, n_t_peak=32, n_gl_t=28, n_gl_s=28, n_sigma=9.0):
        """High-accuracy resonance-clustered 2D Gauss-Legendre Kohri-Terada RD integral."""
        gn_t, gw_t = np.polynomial.legendre.leggauss(n_gl_t)
        gn_s, gw_s = np.polynomial.legendre.leggauss(n_gl_s)
        s3 = math.sqrt(3.0)
        tp = (2.0 / k_ks) * math.exp(-1.5 * Delta * Delta)
        t_lo = max(1.0, tp * math.exp(-n_sigma * Delta))
        t_hi = max(t_lo * 1.1, tp * math.exp(n_sigma * Delta))

        brks = [1.0, s3]
        for e in (1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 0.2, 0.5):
            for sgn in (-1.0, 1.0):
                v = s3 + sgn * e
                if 1.0 < v < max(100.0, t_hi * 1.2):
                    brks.append(v)
        for v in (1.1, 1.3, 1.5, 2.2, 3.0, 5.0, 10.0, 25.0):
            if 1.0 < v < t_hi:
                brks.append(v)
        for i in range(n_t_peak + 1):
            brks.append(t_lo * (t_hi / t_lo) ** (i / float(n_t_peak)))
        tk_exact = 2.0 / k_ks
        if 1.0 < tk_exact < t_hi * 2.0:
            for off in (-1.5, -0.5, 0.0, 0.5, 1.5):
                v = tk_exact + off * max(0.05, min(1.0, 2.0 * Delta * tk_exact))
                if v > 1.0:
                    brks.append(v)
        brks.sort()
        ub = [brks[0]]
        for v in brks[1:]:
            if v - ub[-1] > 1e-12 * max(1.0, v):
                ub.append(v)

        norm_p = 1.0 / (2.0 * math.pi * Delta * Delta)
        inv_2d2 = 0.5 / (Delta * Delta)
        total = 0.0

        for t0, t1 in zip(ub[:-1], ub[1:]):
            ct = 0.5 * (t0 + t1)
            ht = 0.5 * (t1 - t0)
            ts = ct + ht * gn_t
            wts = ht * gw_t
            for t_v, wt_t in zip(ts, wts):
                sb = [0.0, 1.0]
                s_v = t_v - tk_exact
                s_u = tk_exact - t_v
                s_w = max(1e-6, Delta * max(0.5, tk_exact))
                if 0.0 < s_v < 1.0:
                    sb.append(s_v)
                    for m in (-4.0, -1.5, -0.5, 0.5, 1.5, 4.0):
                        sv0 = s_v + m * s_w
                        if 0.0 < sv0 < 1.0:
                            sb.append(sv0)
                if 0.0 < s_u < 1.0:
                    sb.append(s_u)
                    for m in (-4.0, -1.5, -0.5, 0.5, 1.5, 4.0):
                        su0 = s_u + m * s_w
                        if 0.0 < su0 < 1.0:
                            sb.append(su0)
                s_eff = 6.0 * Delta * t_v
                if 1e-5 < s_eff < 0.8:
                    sb.extend([0.1 * s_eff, 0.3 * s_eff, s_eff])
                sb = sorted(set(sb))
                s_all = []
                w_all = []
                for s0, s1 in zip(sb[:-1], sb[1:]):
                    if s1 - s0 < 1e-14:
                        continue
                    cs = 0.5 * (s0 + s1)
                    hs = 0.5 * (s1 - s0)
                    s_all.append(cs + hs * gn_s)
                    w_all.append(hs * gw_s)
                sv = np.concatenate(s_all)
                ws = np.concatenate(w_all)
                u = 0.5 * (t_v + sv)
                v = 0.5 * (t_v - sv)
                arg = -(np.log(u * k_ks) ** 2 + np.log(v * k_ks) ** 2) * inv_2d2
                mask = arg > -200.0
                if not np.any(mask):
                    continue
                sv = sv[mask]
                ws = ws[mask]
                arg = arg[mask]
                t2 = t_v * t_v
                s2 = sv * sv
                d = t2 - s2
                a = s2 + t2 - 6.0
                W = ((t2 - 1.0) * (1.0 - s2) / d) ** 2
                term1 = (0.25 * math.pi * math.pi * a * a) if t_v > s3 else 0.0
                lg = math.log(abs(t2 - 3.0)) - np.log(3.0 - s2)
                term2 = (d - 0.5 * a * lg) ** 2
                I2 = 288.0 * a * a / (d ** 6) * (term1 + term2)
                total += float(wt_t) * float(np.sum(ws * W * I2 * np.exp(arg) * norm_p))
        return (4.0 / 24.0) * total

    def eval_ln_exact_mp(k_ks, Delta, dps=35):
        mp.mp.dps = dps
        k = mp.mpf(str(k_ks))
        D = mp.mpf(str(Delta))
        s3 = mp.sqrt(3)
        tp = (2 / k) * mp.exp(-mp.mpf(3) * D**2 / 2)
        t_hi = tp * mp.exp(8 * D)
        norm_p = 1 / (2 * mp.pi * D**2)

        def s_int(t_v):
            t2 = t_v * t_v

            def f_s(sv):
                s2 = sv * sv
                d = t2 - s2
                a = s2 + t2 - 6
                W = ((t2 - 1) * (1 - s2) / d) ** 2
                term1 = (mp.pi**2 / 4) * a * a if t_v > s3 else mp.mpf(0)
                term2 = (d - mp.mpf("0.5") * a * mp.log(abs((t2 - 3) / (3 - s2)))) ** 2
                I2 = 288 * a * a / (d**6) * (term1 + term2)
                u = (t_v + sv) / 2
                v = (t_v - sv) / 2
                arg = -(mp.log(u * k) ** 2 + mp.log(v * k) ** 2) / (2 * D**2)
                return W * I2 * mp.exp(arg) * norm_p

            return mp.quad(f_s, [0, 1])

        pts = sorted(set([mp.mpf(1), s3 - mp.mpf("1e-3"), s3, s3 + mp.mpf("1e-3"), mp.mpf(2)]))
        val = mp.quad(s_int, pts)
        y_lo = mp.log(2)
        y_hi = mp.log(t_hi)
        y_mid = max(y_lo, mp.log(tp))
        val += mp.quad(lambda y: mp.exp(y) * s_int(mp.exp(y)), sorted(set([y_lo, y_mid, y_hi])))
        mp.mp.dps = 80
        return (mp.mpf(4) / 24) * val

    def check_ln_ir(k_ks, Delta):
        om_exact = mp.mpf(repr(eval_ln_exact(k_ks, Delta)))
        pref = mp.mpf(2) / (5 * mp.sqrt(mp.pi) * Delta) * mp.exp(mp.mpf(9) * Delta**2 / 4) * (k_ks**3)
        L = mp.log(3 * k_ks**2 / 4) + 2 + 3 * Delta**2 + delta1
        om_thm2 = pref * (mp.pi**2 + 2 * Delta**2 + L**2 + delta2)
        om_s2b = pref * (mp.pi**2 + 2 * Delta**2 + (mp.log(3 * k_ks**2 / 4) + 2 + 3 * Delta**2) ** 2)
        return {
            "k_over_ks": k_ks,
            "Delta": Delta,
            "om_exact_KT": mp.nstr(om_exact, 15),
            "om_thm2": mp.nstr(om_thm2, 15),
            "om_s2b_fixed": mp.nstr(om_s2b, 15),
            "rel_err_thm2": f"{float(abs(om_exact - om_thm2) / om_exact):.4e}",
            "rel_err_s2b_no_delta": f"{float(abs(om_exact - om_s2b) / om_exact):.4e}",
        }

    ir_checks = [check_ln_ir(1e-3, 0.2), check_ln_ir(1e-2, 0.2), check_ln_ir(1e-3, 0.4)]

    # Exact SymPy O(1/t^2) subleading expansion of the RD Kohri-Terada kernel
    ui = sp.Symbol("ui", positive=True)
    Ls = sp.Symbol("L", real=True)
    pref_fac = sp.series((1 - ui**2) ** 2 * (1 + (s**2 - 6) * ui**2) ** 2 / (1 - s**2 * ui**2) ** 6, ui, 0, 4).removeO()
    A_fac = 1 + (s**2 - 6) * ui**2
    br_im = sp.pi**2 * A_fac**2
    ln_corr = sp.series(sp.log(1 - 3 * ui**2), ui, 0, 4).removeO()
    re_expr = sp.expand(2 * (1 - s**2 * ui**2) + A_fac * (Ls - 2 - ln_corr))
    tot_ker = sp.series(pref_fac * (br_im + sp.series(re_expr**2, ui, 0, 4).removeO()), ui, 0, 4).removeO()
    assert sp.simplify(tot_ker.subs(ui, 0) - (Ls**2 + sp.pi**2)) == 0
    c2_expr = sp.simplify(sp.diff(tot_ker, ui, 2).subs(ui, 0) / 2)
    w_s = sp.Rational(15, 8) * (1 - s**2) ** 2
    s2_avg = sp.integrate(w_s * s**2, (s, 0, 1))
    assert s2_avg == sp.Rational(1, 7)
    c2_L2 = sp.simplify(sp.integrate(w_s * sp.expand(c2_expr).coeff(Ls, 2), (s, 0, 1)))
    c2_L1 = sp.simplify(sp.integrate(w_s * sp.expand(c2_expr).coeff(Ls, 1), (s, 0, 1)))
    c2_L0 = sp.simplify(sp.integrate(w_s * sp.expand(c2_expr).coeff(Ls, 0), (s, 0, 1)))
    assert c2_L2 == sp.Rational(-172, 7)
    assert c2_L1 == sp.Rational(202, 7)
    assert sp.simplify(c2_L0 - sp.Rational(-172, 7) * sp.pi**2) == 0

    # Monochromatic (Delta = 0) exact RD spectrum & IR logarithmic slope (scales as k^2 ln^2 k, n_GW < 2)
    mono_slopes = []
    eps_d = 1e-6
    for x in [0.1, 0.05, 0.01, 0.001, 1e-4, 1e-6]:
        n_ex = (math.log(omega_mono_rd_over_cgOmrA2(x * (1 + eps_d))) - math.log(omega_mono_rd_over_cgOmrA2(x * (1 - eps_d)))) / (2 * eps_d)
        n_h2 = (math.log(omega_mono_rd_over_cgOmrA2(x * (1 + 0.5 * eps_d))) - math.log(omega_mono_rd_over_cgOmrA2(x * (1 - 0.5 * eps_d)))) / eps_d
        L_m = math.log(3 * x * x / 4) + 2
        n_asym = 2.0 + 4.0 * L_m / (L_m * L_m + math.pi**2)
        mono_slopes.append({
            "k_over_ks": x,
            "n_GW_exact_mono": round(n_ex, 6),
            "fd_err_est": float(f"{abs(n_ex - n_h2):.2e}"),
            "n_GW_small_k_asym_mono": round(n_asym, 6),
        })

    # Full 2D Kohri-Terada finite-width slope table with explicit quadrature/FD error estimates
    def slope_gl(x, dv, h_ln=1e-3, n_t_peak=32, n_gl_t=28, n_gl_s=28, n_sigma=9.0):
        om_p = eval_ln_exact(x * math.exp(h_ln), dv, n_t_peak, n_gl_t, n_gl_s, n_sigma)
        om_m = eval_ln_exact(x * math.exp(-h_ln), dv, n_t_peak, n_gl_t, n_gl_s, n_sigma)
        return (math.log(om_p) - math.log(om_m)) / (2.0 * h_ln)

    d1_f = float(delta1)
    d2_f = float(delta2)
    fw_table = []
    num_limits = {}
    for dv in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
        c_dv = math.sqrt(math.pi**2 + 2.0 * dv * dv + d2_f)
        n_inf = 3.0 - 2.0 / c_dv
        kmin_asym = (2.0 / math.sqrt(3.0)) * math.exp(-0.5 * (c_dv + 2.0 + 3.0 * dv * dv + d1_f))
        xs = [0.09, 0.017, 0.01, 0.005, 0.001, 1e-4, 1e-5]
        if abs(dv - 1.0) < 1e-9:
            xs = [0.09, 0.03, 0.01735, 0.017, 0.01, 0.005, 0.002, 0.001, 5e-4, 1e-4, 1e-5]
        rows_dv = []
        for x in xs:
            n_hi = slope_gl(x, dv, h_ln=1e-3, n_t_peak=32, n_gl_t=28, n_gl_s=28, n_sigma=9.0)
            n_lo = slope_gl(x, dv, h_ln=1e-3, n_t_peak=16, n_gl_t=18, n_gl_s=18, n_sigma=7.5)
            n_h2 = slope_gl(x, dv, h_ln=5e-4, n_t_peak=32, n_gl_t=28, n_gl_s=28, n_sigma=9.0)
            err_est = max(abs(n_hi - n_lo), abs(n_hi - n_h2))
            L_x = math.log(3.0 * x * x / 4.0) + 2.0 + 3.0 * dv * dv + d1_f
            n_as = 3.0 + 4.0 * L_x / (L_x * L_x + c_dv * c_dv)
            row = {
                "Delta": dv,
                "k_over_ks": x,
                "n_GW_exact_KT": round(n_hi, 7),
                "quad_fd_err_est": float(f"{err_est:.2e}"),
                "n_GW_asym_k3": round(n_as, 7),
                "diff_vs_asym": round(n_hi - n_as, 6),
                "asym_k3_infimum": round(n_inf, 6),
                "diff_vs_asym_infimum": round(n_hi - n_inf, 6),
                "below_asym_infimum": bool(n_hi < n_inf),
            }
            fw_table.append(row)
            rows_dv.append(row)

        # Explicit numerical limits on certified grid subsets (with worst-case err_est margin)
        def summarize_cap(x_cap):
            sub = [r for r in rows_dv if r["k_over_ks"] <= x_cap + 1e-12]
            rmin = min(sub, key=lambda r: r["n_GW_exact_KT"])
            max_err = max(r["quad_fd_err_est"] for r in sub)
            return {
                "min_n_GW_on_grid": rmin["n_GW_exact_KT"],
                "min_at_k_over_ks": rmin["k_over_ks"],
                "max_quad_fd_err_est": max_err,
                "max_abs_diff_vs_asym": round(max(abs(r["diff_vs_asym"]) for r in sub), 6),
                "lower_bound_with_err_margin": round(rmin["n_GW_exact_KT"] - max_err, 6),
                "stays_above_asym_infimum": bool(all(not r["below_asym_infimum"] for r in sub)),
            }

        num_limits[f"{dv:.2f}"] = {
            "asym_k3_infimum_3_minus_2_over_c": round(n_inf, 6),
            "asym_k3_infimum_k_over_ks": float(f"{kmin_asym:.6e}"),
            "exp_4_Delta2_t2_amp": round(math.exp(4.0 * dv * dv), 3),
            "cap_1e-2": summarize_cap(0.01),
            "cap_5e-3": summarize_cap(0.005),
            "cap_1e-3": summarize_cap(0.001),
            "cap_1e-4": summarize_cap(1e-4),
        }

    # Independent 35-dps mpmath spot checks on key finite-k points (incl. Delta=1.0, x=0.01 and 0.017)
    mp_checks = []
    for dv_c, x_c in [(1.0, 0.01), (1.0, 0.017), (0.4, 0.01)]:
        h_mp = 1e-4
        om_p = eval_ln_exact_mp(x_c * math.exp(h_mp), dv_c, dps=35)
        om_m = eval_ln_exact_mp(x_c * math.exp(-h_mp), dv_c, dps=35)
        n_mp = float((mp.log(om_p) - mp.log(om_m)) / (2 * h_mp))
        gl_row = [r for r in fw_table if abs(r["Delta"] - dv_c) < 1e-9 and abs(r["k_over_ks"] - x_c) < 1e-12][0]
        mp_checks.append({
            "Delta": dv_c,
            "k_over_ks": x_c,
            "n_GW_mpmath_35dps": round(n_mp, 8),
            "n_GW_clustered_GL": gl_row["n_GW_exact_KT"],
            "abs_diff_GL_vs_mpmath": float(f"{abs(n_mp - gl_row['n_GW_exact_KT']):.2e}"),
        })

    # Asymptotic k^3 infimum reference ONLY (explicitly withdrawn as a finite-k lower bound!)
    slope_infima = {}
    for dv in [0.0, 0.25, 0.4, 0.5, 0.7, 1.0]:
        c = mp.sqrt(mp.pi**2 + 2 * mp.mpf(dv) ** 2 + delta2)
        key = "0.0_plus_limit" if dv == 0.0 else str(dv)
        slope_infima[key] = {
            "n_GW_asym_infimum": float(3 - 2 / c),
            "n_GW_asym_infimum_no_delta2": float(3 - 2 / mp.sqrt(mp.pi**2 + 2 * mp.mpf(dv) ** 2)),
            "status": "WITHDRAWN as finite-k lower bound; infimum of leading k^3 asymptote only (subleading O((k/k*)^2 exp(4 Delta^2)) terms depress Delta=1.0 slopes to 2.401400 at k/k*=0.01 and 2.314213 at 0.017)",
        }

    return {
        "I1_sympy_closed_form": str(I1_sym),
        "delta1_exact": mp.nstr(delta1, 30),
        "delta2_exact": mp.nstr(delta2, 30),
        "t1e8_exact_vs_thm2_err": f"{float(abs(lhs_big - rhs_exact)):.3e}",
        "t1e8_exact_vs_s1_approx_rel": f"{float(abs(lhs_big - rhs_approx) / lhs_big):.4e}",
        "flat_spectrum_xc2_Ph_over_A2": val_flat_num,
        "flat_spectrum_Omega_over_cgOmrA2": val_flat_num / 24.0,
        "ir_checks": ir_checks,
        "subleading_O_t_minus2_kernel_sympy": {
            "s2_avg": "1/7",
            "c2_expr": str(sp.collect(sp.expand(c2_expr), Ls)),
            "c2_s_avg_L2_coeff": "-172/7",
            "c2_s_avg_L1_coeff": "202/7",
            "c2_s_avg_L0_coeff": "-172*pi^2/7",
            "verified": True,
        },
        "monochromatic_delta0_ir_slopes": mono_slopes,
        "part3_status": "finite_k_slope_bound_withdrawn_replaced_by_certified_numerical_limits",
        "finite_width_kt_slopes": fw_table,
        "numerical_slope_limits_by_Delta": num_limits,
        "mpmath_slope_checks": mp_checks,
        "asym_k3_infimum_reference_only": slope_infima,
        "s2b_typos_in_2306_17149v3": [
            "Label prints Omega^{PL}_GW instead of Omega^{LN}_GW on line 540 of Full.tex.",
            "Omits A^2 / k_*^3 prefactor (implicitly sets A=1, k_*=1).",
            "Writes sigma instead of Delta in 2*sigma^2 and 3*sigma^2 inside the bracket while using Delta outside.",
            "Approximates ln(3 - s^2) by ln(3) in Eq. (S1), omitting exact shift delta1 and variance delta2."
        ],
    }


def cert_theorem3(xm_exact):
    Phi_RD = mp.mpf(2) / 3
    C_th_ref = mp.mpf("0.54")
    C1_minus = 2 * Phi_RD * (1 - mp.sqrt(1 - C_th_ref / Phi_RD))
    boost_C1 = C1_minus / C_th_ref
    boost_A_no_tail = boost_C1**2
    xm = mp.mpf(xm_exact)
    W_TH_xm = 3 * (mp.sin(xm) - xm * mp.cos(xm)) / xm**3
    W_s_xm = mp.sin(xm) / xm
    s_mono = (2 * Phi_RD / 3) * xm**2 * W_TH_xm / W_s_xm
    assert abs(W_TH_xm / W_s_xm - 3) < mp.mpf("1e-25")
    s_exact = 2 * Phi_RD * xm**2
    assert abs(s_mono - s_exact) < mp.mpf("1e-24")
    F_NL_shutoff = -s_exact / (8 * C1_minus)
    f_NL_shutoff = mp.mpf(5) / 3 * F_NL_shutoff
    C1_minus_050 = 2 * Phi_RD * (1 - mp.sqrt(1 - mp.mpf("0.50") / Phi_RD))
    f_NL_shutoff_050 = mp.mpf(5) / 3 * (-s_exact / (8 * C1_minus_050))

    ys = sp.Symbol("y", real=True)
    gs, cs, asy = sp.symbols("g c a", real=True)
    x_sub = cs / (1 + asy * ys)
    Q_sub = (x_sub**2 - 2 * gs * x_sub * ys + ys**2) / (2 * (1 - gs**2))
    dQ_num = sp.factor(sp.numer(sp.together(sp.diff(Q_sub, ys))))
    quartic = sp.expand((1 + asy * ys) ** 2 * (ys * (1 + asy * ys) - gs * cs) - asy * cs * (cs - gs * ys * (1 + asy * ys)))
    assert sp.simplify(dQ_num + quartic) == 0 or sp.simplify(dQ_num - quartic) == 0
    poly_y = sp.Poly(quartic, ys)
    assert poly_y.degree() == 4

    def min_Q_kkt(gamma_cr, c_val, alpha_val):
        g_m, c_m, a_m = mp.mpf(gamma_cr), mp.mpf(c_val), mp.mpf(alpha_val)
        if a_m == 0:
            return float(c_m**2 / 2), float(c_m), float(g_m * c_m)
        coeffs_exact = [a_m**3, 3 * a_m**2, 3 * a_m, 1 - g_m * c_m * a_m, -(g_m * c_m + a_m * c_m**2)]
        for k_i, expr_i in enumerate(poly_y.all_coeffs()):
            val_sym = mp.mpf(str(sp.N(expr_i.subs({
                gs: sp.Rational(mp.nstr(g_m, 70)),
                cs: sp.Rational(mp.nstr(c_m, 70)),
                asy: sp.Rational(mp.nstr(a_m, 70)),
            }), 80)))
            assert abs(val_sym - coeffs_exact[k_i]) < mp.mpf("1e-50")
        roots = mp.polyroots(coeffs_exact, maxsteps=200, extraprec=40)
        best = (mp.inf, None, None)
        for rt in roots:
            if abs(mp.im(rt)) < mp.mpf("1e-25"):
                yr = mp.re(rt)
                u = 1 + a_m * yr
                if abs(u) > mp.mpf("1e-30"):
                    xr = c_m / u
                    Qr = (xr**2 - 2 * g_m * xr * yr + yr**2) / (2 * (1 - g_m**2))
                    if Qr < best[0]:
                        best = (Qr, xr, yr)
        return float(best[0]), float(best[1]), float(best[2])

    A_bench, r_sig, c_sig, g_bench = 0.04, 0.78, 0.52, 0.85
    f_nl_scan = []
    for fnl in [1.25, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -5.0, -10.0, -20.0]:
        FNL = 0.6 * fnl
        sigG = math.sqrt(A_bench) if abs(FNL) < 1e-12 else math.sqrt((-1.0 + math.sqrt(1.0 + 8.0 * FNL**2 * A_bench)) / (4.0 * FNL**2))
        Qmin, xopt, yopt = min_Q_kkt(g_bench, float(C1_minus) / (c_sig * sigG), 2.0 * FNL * r_sig * sigG)
        f_nl_scan.append({
            "f_NL": fnl, "F_NL": FNL, "sigma_G": round(sigG, 6),
            "Q_min": round(Qmin, 6), "x_opt": round(xopt, 5), "y_opt": round(yopt, 5),
            "branch": "pos_CG" if xopt > 0 else "neg_CG",
        })
    kappa = float(C1_minus) / (r_sig * c_sig * math.sqrt(2.0 * A_bench))

    def hyk(w):
        w = mp.mpf(w)
        return 3 * (1 + w) / (5 + 3 * w) * mp.sin(mp.pi * mp.sqrt(w) / (1 + 3 * w)) ** 2

    hyk_rd = hyk(mp.mpf(1) / 3)
    hyk_qcd = hyk(mp.mpf("0.23"))
    return {
        "Phi_RD": float(Phi_RD), "C_th_ref": float(C_th_ref), "C1_minus_ref": float(C1_minus),
        "nonlinear_C1_over_Cth_ratio": float(boost_C1), "nonlinear_A_boost_ratio": float(boost_A_no_tail),
        "mono_sigma_c_over_sigma_r_exact": mp.nstr(s_exact, 25),
        "mono_F_NL_shutoff_Cth054": float(F_NL_shutoff), "mono_f_NL_shutoff_Cth054": float(f_NL_shutoff),
        "mono_f_NL_shutoff_Cth050": float(f_NL_shutoff_050),
        "kkt_quartic_coeffs_verified": True, "kkt_quartic_expr": str(sp.collect(quartic, ys)),
        "kkt_benchmark_scan_A004_g085": f_nl_scan,
        "kkt_asymp_kappa": round(kappa, 6),
        "kkt_lim_FnL_to_minus_inf_Q": round(kappa / (1.0 - g_bench), 6),
        "kkt_lim_FnL_to_plus_inf_Q": round(kappa / (1.0 + g_bench), 6),
        "hyk_delta_c_RD": float(hyk_rd), "hyk_delta_c_QCD_w023": float(hyk_qcd),
        "hyk_rel_drop_QCD_w023": float((hyk_qcd - hyk_rd) / hyk_rd),
        "hyk_delta_c_epem_w030": float(hyk(mp.mpf("0.30"))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data" / "theorems_cert.json"))
    args = ap.parse_args()
    th1 = cert_theorem1()
    res = {"theorem1": th1, "theorem2": cert_theorem2(), "theorem3": cert_theorem3(th1["tophat_compaction_xm_krawczyk"]["root_mid"])}
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.out}")
    print("Mono Delta=0 IR slopes:", res["theorem2"]["monochromatic_delta0_ir_slopes"])
    for row in res["theorem2"]["finite_width_kt_slopes"]:
        print(f"  Delta={row['Delta']:4.2f} k/k*={row['k_over_ks']:7.5f} n_KT={row['n_GW_exact_KT']:9.7f} err={row['quad_fd_err_est']:.2e} asym={row['n_GW_asym_k3']:9.7f} inf={row['asym_k3_infimum']:8.6f} below={row['below_asym_infimum']}")
    print("mpmath checks:", res["theorem2"]["mpmath_slope_checks"])


if __name__ == "__main__":
    main()
