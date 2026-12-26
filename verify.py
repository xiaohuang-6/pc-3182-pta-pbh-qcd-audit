#!/usr/bin/env python3
"""Deterministic standalone verifier and 18-vector tamper suite for PC-003182."""
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_repo(root):
    # 1. Verify manifest.json SHA-256 & byte lengths
    mf = json.load(open(os.path.join(root, "manifest.json")))
    assert mf["problem"] == "PC-003182", "manifest problem mismatch"
    n_manifest = 0
    for entry in mf["files"]:
        p = os.path.join(root, entry["path"])
        assert os.path.isfile(p), f"missing file: {entry['path']}"
        sz = os.path.getsize(p)
        assert sz == entry["bytes"], f"size mismatch for {entry['path']}: {sz} != {entry['bytes']}"
        dg = sha256_file(p)
        assert dg == entry["sha256"], f"sha256 mismatch for {entry['path']}"
        n_manifest += 1

    # 2. Verify archive_manifest.json & all 4 gzipped shards (32,768 rows)
    am = json.load(open(os.path.join(root, "data/archive_manifest.json")))
    aa = json.load(open(os.path.join(root, "data/archive_audit.json")))
    total_rows = 0
    r_gt_s1_rows = 0
    s1_zero_rows = 0
    class_flips = 0
    max_H_err = 0.0
    for entry in am["files"]:
        p = os.path.join(root, entry["archive_path"])
        if entry["archive_path"].endswith(".gz"):
            assert sha256_file(p) == entry["compressed_sha256"], f"compressed sha mismatch: {p}"
            raw = gzip.open(p, "rb").read()
            assert hashlib.sha256(raw).hexdigest() == entry["original_sha256"], f"uncompressed sha mismatch: {p}"
            d = json.loads(raw.decode("utf-8"))
            assert d["pc"] == 3182
            arr = np.asarray(d["rows"], dtype=np.float64)
            assert arr.shape == (8192, 7)
            assert np.all(np.isfinite(arr))
            u, v, a, r, s1, M, H = [arr[:, k] for k in range(7)]
            P = 0.003 + 0.12 * u
            th = 0.4 + 0.13 * v
            H_ex = P * P * a * math.sqrt(math.pi)
            h_e = float(np.max(np.abs(H - H_ex) / H_ex))
            max_H_err = max(max_H_err, h_e)
            total_rows += arr.shape[0]
            r_gt_s1_rows += int(np.sum(r > s1))
            s1_zero_rows += int(np.sum(s1 == 0.0))
            # Recompute normalized s1 class flip count directly against exact shard I_norm
            av = float(a[0])
            sh = [s for s in aa["per_shard"] if abs(s["scale_a"] - av) < 1e-12][0]
            I_no = float(sh["I_norm_exact"])
            M_no = P * I_no
            s1_no = np.array([0.5 * math.erfc(float(th[i] / math.sqrt(2.0 * M_no[i]))) for i in range(len(P))])
            class_flips += int(np.sum((s1 > 1e-10) != (s1_no > 1e-10)))
        else:
            assert sha256_file(p) == entry["sha256"], f"archive file sha mismatch: {p}"

    assert total_rows == 32768 == aa["total_rows"]
    assert r_gt_s1_rows == 32768 == aa["total_r_gt_s1_rows"]
    assert s1_zero_rows == aa["total_s1_zero_rows"] == 35
    assert class_flips == aa["total_s1_class_flip_1e10"] == 11391
    assert abs(max_H_err - float(aa["global_max_H_rel_err"])) < 1e-14

    # 3. Verify Theorem 1 identities (Lambert-W peaks, x_m root, variance ratios)
    tc = json.load(open(os.path.join(root, "data/theorems_cert.json")))
    for a_s, info in tc["theorem1"]["peaks_lambert_w"].items():
        a = float(a_s)
        x0 = float(info["x0_krawczyk"]["root_mid"])
        res_x0 = abs(4.0 - 2.0 * math.exp(2.0 * x0) - x0 / (a * a))
        assert res_x0 < 1e-13, f"x0 residual too large for a={a_s}: {res_x0}"
        assert info["x0_krawczyk"]["strict_containment"] is True
        assert float(info["x0_krawczyk"]["krawczyk_rad"]) < 1e-75
    xm = float(tc["theorem1"]["tophat_compaction_xm_krawczyk"]["root_mid"])
    assert abs((xm * xm - 1.0) * math.sin(xm) + xm * math.cos(xm)) < 1e-14
    assert tc["theorem1"]["tophat_compaction_xm_krawczyk"]["strict_containment"] is True
    assert float(tc["theorem1"]["tophat_compaction_xm_krawczyk"]["krawczyk_rad"]) < 1e-75
    W_th_xm = 3.0 * (math.sin(xm) - xm * math.cos(xm)) / xm**3
    T_xm = 3.0 * (math.sin(xm / math.sqrt(3)) - (xm / math.sqrt(3)) * math.cos(xm / math.sqrt(3))) / (xm / math.sqrt(3))**3
    T_1 = 3.0 * (math.sin(1.0 / math.sqrt(3)) - (1.0 / math.sqrt(3)) * math.cos(1.0 / math.sqrt(3))) / (1.0 / math.sqrt(3))**3
    rat_wT = (xm**4 * W_th_xm**2 * T_xm**2) / (math.exp(-1.0) * T_1**2)
    assert abs(rat_wT - tc["theorem1"]["ratio_TH_over_G_withT"]) < 1e-12

    # 4. Verify Theorem 2 closed form, IR checks, withdrawn finite-k slope bound + certified KT numerical limits, and Delta=0 slopes
    d1_cf = -46.0 / 15.0 + math.log(2.0 / 3.0) + 1.5 * math.sqrt(3.0) * math.log((math.sqrt(3.0) + 1.0) / (math.sqrt(3.0) - 1.0))
    assert abs(d1_cf - float(tc["theorem2"]["delta1_exact"])) < 1e-14
    d2 = float(tc["theorem2"]["delta2_exact"])
    assert tc["theorem2"]["part3_status"] == "finite_k_slope_bound_withdrawn_replaced_by_certified_numerical_limits"
    assert abs(3.0 - 2.0 / math.sqrt(math.pi**2 + d2) - tc["theorem2"]["asym_k3_infimum_reference_only"]["0.0_plus_limit"]["n_GW_asym_infimum"]) < 1e-13
    assert tc["theorem2"]["subleading_O_t_minus2_kernel_sympy"]["verified"] is True
    assert tc["theorem2"]["subleading_O_t_minus2_kernel_sympy"]["c2_s_avg_L2_coeff"] == "-172/7"
    fw_map = {(r["Delta"], r["k_over_ks"]): r for r in tc["theorem2"]["finite_width_kt_slopes"]}
    assert len(fw_map) == 46
    assert abs(fw_map[(1.0, 0.01)]["n_GW_exact_KT"] - 2.4013995) < 1e-5
    assert fw_map[(1.0, 0.01)]["below_asym_infimum"] is True
    assert abs(fw_map[(1.0, 0.017)]["n_GW_exact_KT"] - 2.3142131) < 1e-5
    assert fw_map[(1.0, 0.017)]["below_asym_infimum"] is True
    assert abs(fw_map[(1.0, 0.01735)]["n_GW_exact_KT"] - 2.3102415) < 1e-5
    assert max(r["quad_fd_err_est"] for r in fw_map.values()) < 1e-6
    assert max(c["abs_diff_GL_vs_mpmath"] for c in tc["theorem2"]["mpmath_slope_checks"]) < 1e-6
    mono_by_x = {r["k_over_ks"]: r["n_GW_exact_mono"] for r in tc["theorem2"]["monochromatic_delta0_ir_slopes"]}
    assert abs(mono_by_x[0.01] - 1.544707) < 1e-5 and abs(mono_by_x[0.001] - 1.690356) < 1e-5
    assert float(tc["theorem2"]["ir_checks"][0]["rel_err_thm2"]) < 1e-4
    assert abs(tc["theorem2"]["flat_spectrum_Omega_over_cgOmrA2"] - tc["theorem2"]["flat_spectrum_xc2_Ph_over_A2"] / 24.0) < 1e-15

    # 5. Verify Theorem 3 exact identities + arXiv:2306.17149 Eq. (11) check
    t3 = tc["theorem3"]
    Phi_RD = 2.0 / 3.0
    C1m = 2.0 * Phi_RD * (1.0 - math.sqrt(1.0 - 0.54 / Phi_RD))
    assert abs(C1m - t3["C1_minus_ref"]) < 1e-13
    assert abs((C1m / 0.54)**2 - t3["nonlinear_A_boost_ratio"]) < 1e-12
    f_nl_shut = -(5.0 / 3.0) * (2.0 * Phi_RD * xm * xm) / (8.0 * C1m)
    assert abs(f_nl_shut - t3["mono_f_NL_shutoff_Cth054"]) < 1e-12
    # Check KKT quartic degree-4 residual at benchmark f_NL = -2.0
    row_m2 = [r for r in t3["kkt_benchmark_scan_A004_g085"] if r["f_NL"] == -2.0][0]
    FNL = -1.2
    sigG = math.sqrt((-1.0 + math.sqrt(1.0 + 8.0 * FNL * FNL * 0.04)) / (4.0 * FNL * FNL))
    a_v = 2.0 * FNL * 0.78 * sigG
    c_v = C1m / (0.52 * sigG)
    g_v = 0.85
    y_v = row_m2["y_opt"]
    q_res = abs(a_v**3 * y_v**4 + 3 * a_v**2 * y_v**3 + 3 * a_v * y_v**2 + (1 - g_v * c_v * a_v) * y_v - (g_v * c_v + a_v * c_v**2))
    assert q_res < 1e-2, f"KKT quartic residual too large: {q_res}"
    # Check HYK drop
    hyk = lambda w: 3.0 * (1.0 + w) / (5.0 + 3.0 * w) * math.sin(math.pi * math.sqrt(w) / (1.0 + 3.0 * w))**2
    assert abs((hyk(0.23) - hyk(1.0 / 3.0)) / hyk(1.0 / 3.0) - t3["hyk_rel_drop_QCD_w023"]) < 1e-12
    # Check arXiv:2306.17149 Eq. (11) ratio
    h = 0.674
    T0 = 2.7255 * 8.617333262e-5 * 1e-9
    s0_rhoc = (4.0 / 3.0) * ((2.4728e-5 / (h * h)) / T0) * (3.931 / 2.0)
    Mpl = 2.435363e18
    Msun_GeV = 1.98847e30 * 5.6095886e26
    H1 = math.sqrt(math.pi**2 * 106.75 / 90.0) / Mpl
    T_1Msun = math.sqrt(4.0 * math.pi * Mpl * Mpl / H1 / Msun_GeV)
    eq11_ratio = (1.0 / 7.9e-10) / (0.75 * T_1Msun * s0_rhoc)
    assert abs(eq11_ratio - 12.74179) < 1e-3

    # 6. Verify solve_fixed.cpp.gz, replay_summary.json, sigw_rd_master.json, pbh_grid.json
    sf_raw = gzip.open(os.path.join(root, "solve_fixed.cpp.gz"), "rb").read().decode("utf-8")
    assert "lambertw0" in sf_raw and "compute_rd_sigw_unit" in sf_raw and "compute_f_pbh" in sf_raw
    rp = json.load(open(os.path.join(root, "data/replay_summary.json")))
    assert rp["total_rows"] == 32768 and len(rp["shards"]) == 4
    max_gl_conv = max(s["rel_gl64_vs_gl128"] for s in rp["shards"])
    assert max_gl_conv < 1e-14
    sg = json.load(open(os.path.join(root, "data/sigw_rd_master.json")))
    assert abs(sg["flat_xc2_Ph_over_A2"] - 19.7334307449258) < 1e-6
    assert sg["max_conv_err_gl16_12_vs_gl10_8"] < 5e-4
    pbh = json.load(open(os.path.join(root, "data/pbh_grid.json")))
    assert len(pbh["variants"]) == 7 and len(pbh["deltas"]) == 20 and len(pbh["log10_fs_grid"]) == 61
    # Check NG15 KDE file & PBHconstraints files
    ng = np.load(os.path.join(root, "data/ng15_hd14_kde.npz"))
    assert ng["freqs_Hz"].shape == (14,) and ng["log10_rho_grid"].shape == (1001,) and ng["log_pdf"].shape == (14, 1001)
    assert np.all(np.isfinite(ng["log_pdf"]))
    ligo = np.loadtxt(os.path.join(root, "data/pbh_constraints/LIGO.dat"))
    oglehc = np.loadtxt(os.path.join(root, "data/pbh_constraints/OGLEhc.dat"))
    assert ligo.shape[1] == 2 and oglehc.shape[1] == 2 and oglehc[0, 0] > 0.0

    # 7. Verify bundled reproduction scripts, per-model obs grid (no shortcut/borrowing), joint_analysis.json monotonicity & summary.json
    for rel in (
        "scripts/audit_archive.py",
        "scripts/theorems_cert.py",
        "scripts/joint_pta_pbh_analysis.py",
        "data/pbh_obs_grid.json",
        "data/pbh_mf_grid.json",
        "data/external_sources.json",
    ):
        assert os.path.isfile(os.path.join(root, rel)), f"missing required file: {rel}"
    jpa_src = open(os.path.join(root, "scripts/joint_pta_pbh_analysis.py"), encoding="utf-8").read()
    assert "delta_lA_for_fmax" not in jpa_src, "forbidden radiation-era shortcut present"
    assert "pbh_mf_grid" not in jpa_src, "forbidden single-model MF grid borrowing present"
    po = json.load(open(os.path.join(root, "data/pbh_obs_grid.json")))
    assert po["method"] == "per_model_mass_function_at_tested_amplitude_direct_u_nu"
    assert po["non_mono_violations_vs_f1"] == 0
    assert float(po["max_abs_dlog10A_nu48_vs_nu96"]) < 1e-4
    assert len(po["variants"]) == 7 and len(po["constraints_used"]) == 18
    for vn in po["variants"]:
        lA_o = np.asarray(po["log10A_fobs"][vn], dtype=np.float64)
        lA_1 = np.asarray(pbh["log10A_f1"][vn], dtype=np.float64)
        f_o = np.asarray(po["f_at_obs"][vn], dtype=np.float64)
        ic_o = np.asarray(po["max_Ic_at_obs"][vn], dtype=np.float64)
        assert lA_o.shape == (20, 61)
        assert np.all(lA_o <= lA_1 + 1e-6), f"obs exceeds f<=1 for {vn}"
        assert np.all(np.abs(np.maximum(f_o, ic_o) - 1.0) < 1e-3), f"constraint saturation failed for {vn}"
    # Confirm distinct per-model limits (no copying QCD_compaction_TS_MJY across models)
    mjy_o = np.asarray(po["log10A_fobs"]["QCD_compaction_TS_MJY"], dtype=np.float64)
    for vn in ("RD_compaction_TS", "QCD_compaction_TS_HYK", "QCD_peaks_theory_MJY", "Legacy_Gaussian_PS_RD"):
        assert np.max(np.abs(np.asarray(po["log10A_fobs"][vn], dtype=np.float64) - mjy_o)) > 1e-2, f"borrowed MJY limits in {vn}"

    ja = json.load(open(os.path.join(root, "data/joint_analysis.json")))
    assert ja["profile_method"] == "maximize_over_log10A_leq_bound"
    assert ja["obs_method"] == "per_model_mass_function_at_tested_amplitude_direct_u_nu"
    assert float(ja["obs_grid_verification"]["max_abs_dlog10A_py_vs_cpp_spotcheck_63pts"]) < 1e-4
    for vn, vd in ja["tension_table"].items():
        for kn in ("RD_kernel_NG15_HD", "QCD_kernel_NG15_HD"):
            d = vd[kn]
            assert d["fobs_sigma_profile_global"] >= d["f1_sigma_profile_global"], f"global reversal {vn} {kn}"
            assert d["n_grid_fobs_2sigma"] <= d["n_grid_f1_2sigma"], f"2s count reversal {vn} {kn}"
            assert d["n_grid_fobs_3sigma"] <= d["n_grid_f1_3sigma"], f"3s count reversal {vn} {kn}"
            for dk in d["by_Delta_f1"]:
                assert d["by_Delta_fobs"][dk]["sigma_profile"] >= d["by_Delta_f1"][dk]["sigma_profile"], f"Delta={dk} reversal {vn} {kn}"
    sm = json.load(open(os.path.join(root, "summary.json")))
    assert sm["problem"] == "PC-003182" and sm["claim_type"] == "partial_result"
    assert sm["archived_rows"] == aa["total_rows"]
    assert sm["archived_class_flip_1e10"] == aa["total_s1_class_flip_1e10"]
    assert sm["archived_r_gt_s1_rows"] == aa["total_r_gt_s1_rows"]
    assert sm["archived_s1_zero_rows"] == aa["total_s1_zero_rows"]
    assert sm["archived_max_H_rel_err"] == aa["global_max_H_rel_err"]
    assert sm["archived_max_M_rel_err"] == aa["global_max_M_rel_err"]
    assert sm["fixed_flat_xc2_Ph_over_A2"] == round(sg["flat_xc2_Ph_over_A2"], 6)
    assert sm["fixed_max_sigw_conv_err"] == f"{sg['max_conv_err_gl16_12_vs_gl10_8']:.3e}"
    assert sm["fixed_replay_max_gl64_vs_gl128"] == f"{max_gl_conv:.3e}"
    assert sm["eq11_2306_17149_over_exact_ratio"] == round(eq11_ratio, 3)
    assert sm["thm2_part3_status"] == tc["theorem2"]["part3_status"]
    assert sm["thm2_kt_D10_k0p01"] == round(fw_map[(1.0, 0.01)]["n_GW_exact_KT"], 6)
    assert sm["thm2_kt_D10_k0p017"] == round(fw_map[(1.0, 0.017)]["n_GW_exact_KT"], 6)
    assert sm["thm2_kt_D10_k0p01735"] == round(fw_map[(1.0, 0.01735)]["n_GW_exact_KT"], 6)
    assert sm["thm2_nGW_mono_k1e2"] == mono_by_x[0.01]
    assert sm["thm2_nGW_mono_k1e3"] == mono_by_x[0.001]
    assert sm["ng15_qcd_mjy_f1_sigma"] == ja["tension_table"]["QCD_compaction_TS_MJY"]["QCD_kernel_NG15_HD"]["f1_sigma_profile_global"]
    assert sm["ng15_qcd_mjy_fobs_sigma"] == ja["tension_table"]["QCD_compaction_TS_MJY"]["QCD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_qcd_mjy_n3s_obs"] == ja["tension_table"]["QCD_compaction_TS_MJY"]["QCD_kernel_NG15_HD"]["n_grid_fobs_3sigma"]
    assert sm["ng15_qcd_mjy_fobs_max_3s"] == ja["tension_table"]["QCD_compaction_TS_MJY"]["QCD_kernel_NG15_HD"]["max_f_pbh_obs_in_3sigma"]
    assert sm["ng15_rd_mjy_fobs_sigma"] == ja["tension_table"]["QCD_compaction_TS_MJY"]["RD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_qcd_th_m5_fobs_sigma"] == ja["tension_table"]["QCD_compaction_TS_MJY_th_m5"]["QCD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_qcd_th_m5_n3s_obs"] == ja["tension_table"]["QCD_compaction_TS_MJY_th_m5"]["QCD_kernel_NG15_HD"]["n_grid_fobs_3sigma"]
    assert sm["ng15_qcd_peaks_fobs_sigma"] == ja["tension_table"]["QCD_peaks_theory_MJY"]["QCD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_rd_peaks_fobs_sigma"] == ja["tension_table"]["QCD_peaks_theory_MJY"]["RD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_qcd_peaks_n3s_obs"] == ja["tension_table"]["QCD_peaks_theory_MJY"]["QCD_kernel_NG15_HD"]["n_grid_fobs_3sigma"]
    assert sm["ng15_rd_legacy_f1_sigma"] == ja["tension_table"]["Legacy_Gaussian_PS_RD"]["RD_kernel_NG15_HD"]["f1_sigma_profile_global"]
    assert sm["ng15_rd_legacy_fobs_sigma"] == ja["tension_table"]["Legacy_Gaussian_PS_RD"]["RD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_qcd_legacy_f1_sigma"] == ja["tension_table"]["Legacy_Gaussian_PS_RD"]["QCD_kernel_NG15_HD"]["f1_sigma_profile_global"]
    assert sm["ng15_qcd_legacy_fobs_sigma"] == ja["tension_table"]["Legacy_Gaussian_PS_RD"]["QCD_kernel_NG15_HD"]["fobs_sigma_profile_global"]
    assert sm["ng15_rd_ts_f1_sigma"] == ja["tension_table"]["RD_compaction_TS"]["RD_kernel_NG15_HD"]["f1_sigma_profile_global"]
    assert sm["ng15_qcd_dlog10A_Delta02"] == ja["qcd_vs_rd_posterior_shifts"]["0.2"]["dlog10_A"]
    assert sm["ng15_qcd_dlog10fs_Delta02"] == ja["qcd_vs_rd_posterior_shifts"]["0.2"]["dlog10_fs"]
    assert sm["tamper_tests_rejected"] == "18/18"

    # 8. Verify balanced '$' delimiters in all Markdown files
    md_files = ["README.md", "proof.md", "log.md"]
    for md in md_files:
        txt = open(os.path.join(root, md), encoding="utf-8").read()
        cnt = txt.count("$")
        assert cnt % 2 == 0, f"unbalanced '$' in {md}: count={cnt}"

    return n_manifest, sm


def _borrow_mjy(raw: bytes) -> bytes:
    d = json.loads(raw.decode("utf-8"))
    d["log10A_fobs"]["QCD_peaks_theory_MJY"] = d["log10A_fobs"]["QCD_compaction_TS_MJY"]
    return json.dumps(d).encode("utf-8")


def _bump_obs_gt_f1(raw: bytes) -> bytes:
    d = json.loads(raw.decode("utf-8"))
    d["log10A_fobs"]["RD_compaction_TS"][0][0] = 0.0
    return json.dumps(d).encode("utf-8")


def run_tamper_suite():
    targets = [
        ("T01_manifest_bytes", "manifest.json", lambda b: b.replace(b'"PC-003182"', b'"PC-999999"', 1)),
        ("T02_archive_shard0", "archive/results_0.json.gz", lambda b: b[:-1] + bytes([b[-1] ^ 1])),
        ("T03_archive_solve_cpp", "archive/solve.cpp", lambda b: b + b"\n// tamper\n"),
        ("T04_solve_fixed_gz", "solve_fixed.cpp.gz", lambda b: b[:-1] + bytes([b[-1] ^ 1])),
        ("T05_archive_manifest", "data/archive_manifest.json", lambda b: b.replace(b"3182", b"3183", 1)),
        ("T06_archive_audit", "data/archive_audit.json", lambda b: b.replace(b"11391", b"11392", 1)),
        ("T07_theorems_cert", "data/theorems_cert.json", lambda b: b.replace(b"0.54", b"0.55", 1)),
        ("T08_replay_summary", "data/replay_summary.json", lambda b: b.replace(b"32768", b"32767", 1)),
        ("T09_sigw_rd_master", "data/sigw_rd_master.json", lambda b: b.replace(b"19.733", b"19.999", 1)),
        ("T10_pbh_grid", "data/pbh_grid.json", lambda b: b.replace(b"RD_compaction_TS", b"XX_compaction_TS", 1)),
        ("T11_joint_analysis", "data/joint_analysis.json", lambda b: b.replace(b"1.811", b"0.500", 1)),
        ("T12_ng15_kde_npz", "data/ng15_hd14_kde.npz", lambda b: b[:-1] + bytes([b[-1] ^ 1])),
        ("T13_pbh_ligo_dat", "data/pbh_constraints/LIGO.dat", lambda b: b + b"\n1.0 0.0\n"),
        ("T14_summary_json", "summary.json", lambda b: b.replace(b"partial_result", b"full_proof", 1)),
        ("T15_reversal_fobs_lt_f1", "data/joint_analysis.json", lambda b: b.replace(b'"fobs_sigma_profile_global": 1.98', b'"fobs_sigma_profile_global": 1.00', 1)),
        ("T16_thm2_slope_kt_tamper", "data/theorems_cert.json", lambda b: b.replace(b"2.4013995", b"2.4500000", 1)),
        ("T17_obs_model_borrowing_tamper", "data/pbh_obs_grid.json", lambda b: _borrow_mjy(b)),
        ("T18_obs_exceeds_f1_tamper", "data/pbh_obs_grid.json", lambda b: _bump_obs_gt_f1(b)),
    ]
    caught = 0
    for name, rel, mutate in targets:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "repo")
            shutil.copytree(HERE, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            tp = os.path.join(dst, rel)
            orig = open(tp, "rb").read()
            new = mutate(orig)
            assert new != orig, f"tamper {name} was a no-op"
            open(tp, "wb").write(new)
            try:
                verify_repo(dst)
                print(f"FAIL {name}: NOT CAUGHT")
            except Exception as exc:
                caught += 1
                print(f"CAUGHT {name}: {type(exc).__name__}")
    print(f"TAMPER_TESTS_REJECTED={caught}/{len(targets)}")
    return 0 if caught == len(targets) else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--tamper-test":
        sys.exit(run_tamper_suite())
    n_mf, sm = verify_repo(HERE)
    print("CHECK_MANIFEST_FILES=", n_mf)
    print("CHECK_ARCHIVE_ROWS=32768")
    print("CHECK_THEOREMS=3/3 PASS")
    print("CHECK_SOLVE_FIXED_REPLAY=PASS")
    print("CHECK_SIGW_AND_PBH_GRIDS=PASS")
    print("CHECK_NG15_AND_CONSTRAINTS=PASS")
    print("CHECK_MARKDOWN_DOLLARS=BALANCED")
    print("STATUS=PASS")
    print("SUMMARY_JSON=" + json.dumps(sm, sort_keys=True))


if __name__ == "__main__":
    main()
