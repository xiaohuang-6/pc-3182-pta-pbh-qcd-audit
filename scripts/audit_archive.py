#!/usr/bin/env python3
"""Forensic audit of PC-3182 4-shard precomputed archive (32,768 rows).

Reads repo/archive/results_0..3.json.gz directly and writes data/archive_audit.json
(or --out path). Zero cluster paths; SPDX-License-Identifier: Apache-2.0.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
from math import erfc, sqrt
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50
REPO = Path(__file__).resolve().parent.parent


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def exact_M_unnorm(P, a):
    # M = (16/81) * P * int_{-inf}^{inf} exp(4x - exp(2x) - x^2/(2a^2)) dx
    # Peak x0 solves 4 - 2 exp(2x0) - x0/a^2 = 0 => x0 = 4a^2 - 0.5 W0(4a^2 exp(8a^2))
    a_mp = mp.mpf(a)
    x0 = 4 * a_mp**2 - mp.mpf("0.5") * mp.lambertw(4 * a_mp**2 * mp.exp(8 * a_mp**2))

    def f(x):
        return mp.exp(4 * x - mp.exp(2 * x) - x * x / (2 * a_mp * a_mp))

    val = mp.quad(f, [x0 - 20 * a_mp, x0 - 3 * a_mp, x0, x0 + 2, x0 + mp.mpf("4.5")])
    return mp.mpf(16) / mp.mpf(81) * mp.mpf(P) * val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data" / "archive_audit.json"))
    args = ap.parse_args()

    shards = []
    all_rows = []
    for t in range(4):
        gz_path = REPO / "archive" / f"results_{t}.json.gz"
        raw = gzip.decompress(gz_path.read_bytes())
        d = json.loads(raw.decode("utf-8"))
        assert d["pc"] == 3182 and d["task"] == t
        assert d["columns"] == ["u", "v", "scale", "reference", "modified", "weighted", "diagnostic"]
        arr = np.asarray(d["rows"], dtype=np.float64)
        assert arr.shape == (8192, 7)
        assert np.all(np.isfinite(arr))
        shards.append({
            "task": t,
            "file": f"results_{t}.json",
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "n_rows": int(arr.shape[0]),
            "scale_a": float(arr[0, 2]),
            "scale_all_equal": bool(np.all(arr[:, 2] == 0.25 + 0.25 * t)),
        })
        all_rows.append(arr)

    data = np.vstack(all_rows)
    n_total = int(data.shape[0])
    assert n_total == 32768

    u, v, a, r_arch, s1_arch, M_arch, H_arch = [data[:, k] for k in range(7)]
    P = 0.003 + 0.12 * u
    th = 0.4 + 0.13 * v

    H_exact = P * P * a * math.sqrt(math.pi)
    H_rel_err = np.abs(H_arch - H_exact) / H_exact

    tail_vec = np.vectorize(lambda z: 0.5 * erfc(z / sqrt(2.0)))
    per_shard = []
    M_exact = np.empty_like(M_arch)
    s1_exact = np.empty_like(s1_arch)
    r_exact = np.empty_like(r_arch)

    for t in range(4):
        av = 0.25 + 0.25 * t
        mask = a == av
        I_unnorm = float(exact_M_unnorm(1.0, av))
        norm_fac = math.sqrt(2.0 * math.pi) * av
        I_norm = I_unnorm / norm_fac
        M_ex_t = P[mask] * I_unnorm
        M_no_t = P[mask] * I_norm
        M_exact[mask] = M_ex_t
        r_ex_t = tail_vec(th[mask] / (4.0 * np.sqrt(P[mask]) / 9.0))
        s1_ex_t = tail_vec(th[mask] / np.sqrt(M_ex_t))
        r_nn_t = tail_vec(th[mask] / (4.0 * np.sqrt(P[mask] * math.exp(-1.0)) / 9.0))
        s1_no_t = tail_vec(th[mask] / np.sqrt(M_no_t))
        r_exact[mask] = r_ex_t
        s1_exact[mask] = s1_ex_t

        a_mp = mp.mpf(av)
        x0 = 4 * a_mp**2 - mp.mpf("0.5") * mp.lambertw(4 * a_mp**2 * mp.exp(8 * a_mp**2))

        def fg(x):
            return mp.exp(4 * x - mp.exp(2 * x) - x * x / (2 * a_mp * a_mp))

        I_left = mp.quad(fg, [-7 - 15 * a_mp, -7]) * mp.mpf(16) / mp.mpf(81)
        I_right = mp.quad(fg, [7, 8]) * mp.mpf(16) / mp.mpf(81)
        H_trunc_rel = mp.erfc(mp.mpf(7) / a_mp)

        M_rel_t = np.abs(M_arch[mask] - M_ex_t) / M_ex_t
        H_rel_t = np.abs(H_arch[mask] - H_exact[mask]) / H_exact[mask]
        r_rel_t = np.abs(r_arch[mask] - r_ex_t) / np.maximum(r_ex_t, 1e-300)
        ok_s1 = s1_ex_t > 1e-290
        s1_rel_t = np.abs(s1_arch[mask][ok_s1] - s1_ex_t[ok_s1]) / s1_ex_t[ok_s1]
        ok_rn = r_nn_t > 1e-200
        ok_sn = s1_no_t > 1e-200

        per_shard.append({
            "task": t,
            "scale_a": av,
            "norm_factor_sqrt2pi_a": float(norm_fac),
            "I_unnorm_exact": f"{mp.nstr(mp.mpf(I_unnorm), 20)}",
            "I_norm_exact": f"{I_norm:.17g}",
            "I_norm_over_delta0": float(I_norm / (16.0 / 81.0 * math.exp(-1.0))),
            "lambert_peak_x0": f"{mp.nstr(x0, 20)}",
            "M_trunc_rel_left": f"{mp.nstr(I_left / I_unnorm, 6)}",
            "M_trunc_rel_right": f"{mp.nstr(I_right / I_unnorm, 6)}",
            "H_trunc_rel_erfc7_over_a": f"{mp.nstr(H_trunc_rel, 6)}",
            "max_H_rel_err_vs_exact": f"{float(np.max(H_rel_t)):.6e}",
            "max_M_rel_err_vs_exact": f"{float(np.max(M_rel_t)):.6e}",
            "max_r_rel_err_vs_exact": f"{float(np.max(r_rel_t)):.6e}",
            "max_s1_rel_err_vs_exact_above_1e290": f"{float(np.max(s1_rel_t)):.6e}",
            "s1_exact_zero_rows": int(np.sum(s1_arch[mask] == 0.0)),
            "r_exact_zero_rows": int(np.sum(r_arch[mask] == 0.0)),
            "frac_r_gt_s1": float(np.mean(r_arch[mask] > s1_arch[mask])),
            "r_arch_over_r_norm_narrow_median": float(np.median(r_ex_t[ok_rn] / r_nn_t[ok_rn])),
            "s1_unnorm_over_s1_norm_min": float(np.min(s1_ex_t[ok_sn] / s1_no_t[ok_sn])),
            "s1_unnorm_over_s1_norm_median": float(np.median(s1_ex_t[ok_sn] / s1_no_t[ok_sn])),
            "s1_unnorm_over_s1_norm_max": float(np.max(s1_ex_t[ok_sn] / s1_no_t[ok_sn])),
            "n_s1_arch_gt_1e10": int(np.sum(s1_arch[mask] > 1e-10)),
            "n_s1_norm_gt_1e10": int(np.sum(s1_no_t > 1e-10)),
            "n_s1_class_flip_1e10": int(np.sum((s1_arch[mask] > 1e-10) != (s1_no_t > 1e-10))),
        })

    M_rel_all = np.abs(M_arch - M_exact) / M_exact
    r_rel_all = np.abs(r_arch - r_exact) / np.maximum(r_exact, 1e-300)
    ok_s1_all = s1_exact > 1e-290
    s1_rel_all = np.abs(s1_arch[ok_s1_all] - s1_exact[ok_s1_all]) / s1_exact[ok_s1_all]
    I_unnorms = [float(s["I_unnorm_exact"]) for s in per_shard]
    I_norms = [float(s["I_norm_exact"]) for s in per_shard]

    summary = {
        "pc": "PC-003182",
        "total_rows": n_total,
        "shards": shards,
        "out_of_range_uv": int(np.sum((u < 0) | (u >= 1) | (v < 0) | (v >= 1))),
        "u_min_max": [float(u.min()), float(u.max())],
        "v_min_max": [float(v.min()), float(v.max())],
        "P_min_max": [float(P.min()), float(P.max())],
        "th_min_max": [float(th.min()), float(th.max())],
        "global_max_H_rel_err": f"{float(np.max(H_rel_err)):.6e}",
        "global_max_M_rel_err": f"{float(np.max(M_rel_all)):.6e}",
        "global_max_r_rel_err": f"{float(np.max(r_rel_all)):.6e}",
        "global_max_s1_rel_err_above_1e290": f"{float(np.max(s1_rel_all)):.6e}",
        "setprecision11_expected_rel_floor": "5e-11",
        "total_s1_zero_rows": int(np.sum(s1_arch == 0.0)),
        "total_r_gt_s1_rows": int(np.sum(r_arch > s1_arch)),
        "total_s1_class_flip_1e10": int(sum(s["n_s1_class_flip_1e10"] for s in per_shard)),
        "dead_sig_vs_P_pearson_r": float(np.corrcoef(P, 0.04 + 0.12 * u)[0, 1]),
        "unnorm_integral_ratio_a1_over_a025": I_unnorms[3] / I_unnorms[0],
        "norm_integral_ratio_a1_over_a025": I_norms[3] / I_norms[0],
        "unnorm_total_power_ratio_a1_over_a025": 4.0,
        "missing_r_exp_minus1_variance_factor": math.e,
        "per_shard": per_shard,
        "cataloged_defects": [
            "D1: Unnormalized log-normal power spectrum p(x)=P*exp(-x^2/(2a^2)) omits 1/(sqrt(2*pi)*a), inflating int P_zeta dln k by sqrt(2*pi)*a (0.6267 at a=0.25 to 2.5066 at a=1.00; 4x drift across shards).",
            "D2: Reference tail r=tail(th/(4*sqrt(P)/9)) omits both 1/(sqrt(2*pi)*a) and the Gaussian-window factor exp(-1) in sigma_0^2(k_*^-1) for Delta->0+ (variance inflated by e = 2.7182818 even after normalization).",
            "D3: Linear radiation transfer function T(kR/sqrt(3)) = 3*(sin y - y cos y)/y^3 omitted from M.",
            "D4: Window/threshold incompatibility (Young 2019): Gaussian window W^2=exp(-k^2) paired with real-space top-hat threshold range th in [0.40, 0.53] instead of real-space top-hat window + Musco (2021) shape-dependent C_th(Delta).",
            "D5: Hard-coded radiation-domination factor 4/9 and fixed R=1/k_*; omits QCD crossover w(T), c_s^2(T), Phi(T)=3(1+w)/(5+3w), threshold softening C_th(M_H), and r_m(Delta) optimization.",
            "D6: Omits nonlinear curvature-to-compaction relation C = C_1 - C_1^2/(4*Phi) (intrinsic non-Gaussianity for Gaussian zeta).",
            "D7: Omits Press-Schechter factor of 2, critical collapse scaling M = K*M_H*(C - C_th)^gamma, and radiation-to-equality redshift factor (M_H/Msun)^(-1/2) (order 10^9 amplification for M_H ~ Msun).",
            "D8: Un-convolved SIGW proxy H = int p^2 dln k = P^2*a*sqrt(pi) replaces the 2D Kohri-Terada kernel, c_g(T)*Omega_r0*h^2/24, QCD crossover transfer function, and frequency mapping f(k).",
            "D9: Uniform 65,536-point midpoint rule on [-7, 7] misses exact closed form H=P^2*a*sqrt(pi), truncates Gaussian tails (erfc(7/a)=4.18e-23 at a=1), and outputs setprecision(11) (~5e-11 rounding).",
            "D10: Dead code and coupled RNG: sig=0.04+0.12*u is computed, used in r=tail(th/sig), and immediately overwritten on line 23; normal_distribution G() is unused; P and sig share u.",
            "D11: No comoving peak scale k_* (or frequency f_* / horizon mass M_H), no PTA likelihood (NG15/EPTA), and no observational bounds (DM density, microlensing, LVK mergers, CMB accretion)."
        ],
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}: rows={n_total}, flips={summary['total_s1_class_flip_1e10']}")


if __name__ == "__main__":
    main()
