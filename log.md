# Lab Log — PC-003182

Chronological summary of audit, derivations, solver runs, bug catches, and verification checks (cluster account names, job IDs, hostnames, and local paths redacted).

1. **Duplicate check & primary-source download:** Confirmed zero existing solution issues for `PC-003182` on `OpenRSI-Foundation/physics-commons`. Fetched live problem card and downloaded LaTeX sources for all 7 cited arXiv papers (`2512.18822v2`, `2306.17149v3`, `2307.02399v3`, `2308.08546v2`, `2609.29078v1`, `2601.06024v2`, `2603.05191v2`) plus `2303.07980v2` (Musco–Jedamzik–Young 2023) and `2205.13540` (Karam et al. 2022).
2. **External public data products acquired (with license check):**
   - Official NANOGrav 15-year free-spectrum KDE (`zenodo.org/records/21844115`, CC BY 4.0, 2026-08-07); verified exact `rho -> Omega_GW h^2` conversion `8 pi^4 T_obs f^5 rho^2 / H_100^2` against `A_GW = 2.4e-15, gamma = 13/3` at `f_2 = 3.954 nHz` (`-6.77` vs. data median `-6.82 [-6.92, -6.72]`).
   - `vianvask/PBHconstraints` (MIT License, `arXiv:2601.06024v2`): 20 digitized `.dat` constraint curves (confirmed `OGLEhc.dat` is linear `(M/Msun, f_PBH)`, all others `log10–log10`).
   - `gfranciolini/QCD-SIGW` (`arXiv:2609.29078v1`): noted LGPL-3.0 + extra conditions; copied zero code into this Apache-2.0 repo, using `kernels_ng15.npz` and `flat_spectrum.npz` strictly as external data tables for QCD cross-checks.
3. **Literature discrepancy catches during verification:**
   - First-principles entropy conservation gave `Omega_PBH / beta = 9.9344e7` at `M_H = 1 M_sun, g_* = g_*s = 106.75` (matching `2603.05191v2` `1.0104e8` and `2205.13540` `~1.05e8`), whereas printed `arXiv:2306.17149v3` Eq. (11) gives `1.2658e9` (`12.742x` larger).
   - Identified four typos/omissions in `arXiv:2306.17149v3` SM Eq. (S2b) and derived exact SymPy closed-form `delta_1`, `delta_2` (`891x` IR-tail accuracy gain at `k/k_* = 10^-3, Delta = 0.2`).
   - Noted minor `Omega_DM ≈ 0.12 h^-1` typo in `arXiv:2601.06024v2`.
4. **Forensic audit & Theorem 1–3 certifications (CPU compute node):**
   - Initial `mpmath` `[-inf, inf]` quadrature hung on super-exponential `exp(-exp(2x))`; replaced with certified finite cutoffs (`tail < 1e-80`) and 24-pt split Gauss–Legendre + asymptotic tail for the 2D flat-spectrum check (`19.733039`).
   - Fixed `flint.arb.mid()` string conversion (`radius=False`), hardcoded `x_m` literal (passed directly from Theorem 1 Krawczyk output), and `sp.Rational(mp.nstr(..., 70))` precision comparison. All three theorems passed 80-dps SymPy + `mpmath` + Arb/Krawczyk certifications (`rad <= 1.467e-81` for `x_0(a)`, `1.080e-80` for `x_m`).
5. **Repaired C++17 solver (`solve_fixed.cpp`) & bug catches on CPU compute nodes:**
   - First `srun` accidentally omitted `-n 1` and launched duplicate tasks; cancelled immediately and re-ran cleanly as single-task OpenMP (`-n 1 -c 16`).
   - Caught **`c_g(eta_c)` vs. `c_g(eta_k)` normalization mismatch** when cross-checking `kernels_ng15.npz`: `QCD/RD` initially sat at `0.43–0.51` even at `f_* = 316 nHz` because `kernels_ng15` is evaluated at `eta_c = 400/k_i`. Verifying against `flat_spectrum.npz` confirmed exact `c_g(eta_c) in [0.8087, 0.8406]` (`max rel diff = 0.0000`), restoring `QCD/RD` to `0.926–0.987` at `316 nHz` and `0.357–1.653` at `10 nHz`!
   - Refined `sigw_grid` quadrature from `16×12` vs `10×8` (`0.87%`) to `24×16` vs `16×12` (`max_conv_err = 1.940e-4`; flat benchmark `19.733431`).
   - Caught `x_m` upper bracket clipping at `3.2` for `Delta >= 1.1` in `pbh_grid`; raised bracket to `12.0`, bumped `integrate_ln_q` to 32 panels, and upgraded RD `2*du` to exact QCD Jacobian `|d ln M_H / d ln k_H|`. Re-ran `pbh_grid` + `joint_pta_pbh_analysis.py` cleanly.
6. **Packaging & verification gates:** Built self-contained repository, ran `verify.sh` twice (byte-identical to `check_output.txt`), ran 14-vector `--tamper-test`, verified `PYC_COUNT=0`, `LEAK_HITS=0` (plain + decompressed `.gz`), balanced dollar delimiters in all Markdown files, committed with GitHub noreply identity, pushed to public repo, verified raw `manifest.json` HTTP 200, and re-ran `verify.sh` in a fresh remote clone.
