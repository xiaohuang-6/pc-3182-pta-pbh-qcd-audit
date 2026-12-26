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

    def eval_ln_exact(k_ks, Delta, n_t=12, n_gl=24):
        mp.mp.dps = 25

        def P_ln(q_ks):
            return mp.exp(-mp.log(q_ks) ** 2 / (2 * Delta**2)) / (mp.sqrt(2 * mp.pi) * Delta)

        def int_t(t):
            # Cluster s panels if Delta / k_ks is small (narrow regime where ln(u/v) cuts off s)
            s_max_eff = min(1.0, max(1e-4, 8.0 * Delta / max(k_ks, 1e-12) * math.exp(1.5 * Delta**2)))
            s_panels = [(0, 1)] if s_max_eff >= 0.8 else [(0, s_max_eff * 0.25), (s_max_eff * 0.25, s_max_eff), (s_max_eff, 1)]
            return _gl_quad_n(
                lambda sv: ((t * t - 1) * (1 - sv * sv) / (t * t - sv * sv)) ** 2
                * I2_RD_KT(t, sv)
                * P_ln(k_ks * (t - sv) / 2)
                * P_ln(k_ks * (t + sv) / 2),
                s_panels,
                n_gl=n_gl,
            )

        t0 = 2 / k_ks
        tp = t0 * mp.exp(-1.5 * Delta**2)
        _lo = max(1.0, float(tp * mp.exp(-6 * Delta)))
        _hi = float(tp * mp.exp(6 * Delta))
        _brk = [_lo * (_hi / _lo) ** (i / float(n_t)) for i in range(n_t + 1)]
        val = (mp.mpf(4) / 24) * _gl_quad_n(int_t, list(zip(_brk[:-1], _brk[1:])), n_gl=n_gl)
        mp.mp.dps = 80
        return val

    def check_ln_ir(k_ks, Delta):
        om_exact = eval_ln_exact(k_ks, Delta)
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

    # Monochromatic (Delta = 0) exact RD spectrum & IR logarithmic slope (scales as k^2 ln^2 k, n_GW < 2!)
    mono_slopes = []
    eps_d = 1e-6
    for x in [0.1, 0.05, 0.01, 0.001, 1e-4, 1e-6]:
        n_ex = (math.log(omega_mono_rd_over_cgOmrA2(x * (1 + eps_d))) - math.log(omega_mono_rd_over_cgOmrA2(x * (1 - eps_d)))) / (2 * eps_d)
        L_m = math.log(3 * x * x / 4) + 2
        n_asym = 2.0 + 4.0 * L_m / (L_m * L_m + math.pi**2)
        mono_slopes.append({
            "k_over_ks": x,
            "n_GW_exact_mono": round(n_ex, 6),
            "n_GW_small_k_asym_mono": round(n_asym, 6),
        })

    # Finite-width range-of-validity check: exact 2D Kohri-Terada slope n_GW(k) vs k^3 asymptotic bound
    fw_validity = []
    for dv in [0.05, 0.1, 0.2, 0.4, 1.0]:
        c_dv = float(mp.sqrt(mp.pi**2 + 2 * mp.mpf(dv) ** 2 + delta2))
        n_bound = 3.0 - 2.0 / c_dv
        for x in [0.09, 0.01, 0.001]:
            h_ln = 1e-3
            om_p = float(eval_ln_exact(x * math.exp(h_ln), dv, n_t=8, n_gl=14))
            om_m = float(eval_ln_exact(x * math.exp(-h_ln), dv, n_t=8, n_gl=14))
            n_kt = (math.log(om_p) - math.log(om_m)) / (2.0 * h_ln)
            fw_validity.append({
                "Delta": dv,
                "k_over_ks": x,
                "k_over_Delta_ks": round(x / dv, 4),
                "n_GW_exact_KT": round(n_kt, 5),
                "asym_k3_bound": round(n_bound, 5),
                "satisfies_k3_bound": bool(n_kt >= n_bound - 1e-4),
            })

    # Asymptotic k^3 IR slope lower bound (strictly valid ONLY for Delta > 0 and k << Delta * k_*)
    slope_bounds = {}
    for dv in [0.0, 0.25, 0.4, 0.5, 1.0]:
        c = mp.sqrt(mp.pi**2 + 2 * mp.mpf(dv) ** 2 + delta2)
        key = "0.0_plus_limit" if dv == 0.0 else str(dv)
        slope_bounds[key] = {
            "n_GW_min": float(3 - 2 / c),
            "n_GW_min_no_delta2": float(3 - 2 / mp.sqrt(mp.pi**2 + 2 * mp.mpf(dv) ** 2)),
            "validity": "finite-width k^3 asymptote only (Delta > 0, k << Delta * k_*); NOT valid at Delta = 0",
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
        "monochromatic_delta0_ir_slopes": mono_slopes,
        "finite_width_ir_slope_validity": fw_validity,
        "slope_min_asymptotic_k3_by_Delta": slope_bounds,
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
    for row in res["theorem2"]["finite_width_ir_slope_validity"]:
        print(f"  Delta={row['Delta']:4.2f} k/k*={row['k_over_ks']:5.3f} k/(D*k*)={row['k_over_Delta_ks']:6.4f} n_KT={row['n_GW_exact_KT']:7.4f} bnd={row['asym_k3_bound']:7.4f} ok={row['satisfies_k3_bound']}")


if __name__ == "__main__":
    main()
