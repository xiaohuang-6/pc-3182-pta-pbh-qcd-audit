# PC-003182: Audit, Analytical Theorems, and QCD-Crossover Joint PTA/PBH Analysis

Self-contained **partial result** package for Physics Commons problem **PC-003182** (*"Can the scalar perturbations behind a nanohertz background also make primordial black hole dark matter?"*).

## Scope (Honest Boundary)

This submission does **not** resolve the full open problem `PC-003182` (`arXiv:2609.29078v1`, Sec. VI). Ambiguities between peak theory and threshold statistics, exact non-spherical collapse thresholds, finite-width third-order induced GWs (beyond the monochromatic result of `arXiv:2603.05191v2`), astrophysical SMBHB foreground marginalization, full time-domain pulsar-noise MCMC, and nonlinear LVK merger-rate likelihoods remain open.

## Headline Results

- **Forensic audit of `archive/solve.cpp` (`32,768` rows):** Identified 11 defects (`D1`–`D11`), including missing log-normal normalization `1/(sqrt(2*pi)*a)` (flipping `s_1 > 10^-10` on **`11,391 / 32,768` (`34.8%`)** rows and swinging median `s_1` by **`10^19`** across shards), missing `exp(-1)` in `r` (**`32,768 / 32,768`** rows satisfy `r > s_1`), omitted transfer function, window/threshold mismatch (**`17.5538x`** variance factor with `T`), hard-coded `4/9`, omitted nonlinear compaction and critical collapse/redshift enhancement, dead variable `sig`, un-convolved SIGW proxy `H`, and `setprecision(11)` truncation (`max H err = 1.152e-10`, `max M err = 7.549e-11`).
- **Theorem 1 (80-dps Arb/Krawczyk):** Exact `H = P^2 a sqrt(pi)`, strict log-concavity and Lambert-$W$ peak `x_0(a) = 4a^2 - 0.5 W_0(4a^2 exp(8a^2))` (all 4 shards certified, rad `<= 1.467e-81`), monochromatic top-hat compaction peak `x_m = 2.7437072699922693825611220811203071...` (rad `1.080e-80`), `17.5538x` variance mismatch, and EGS threshold `delta_th = 0.594664` (`alpha_s = 6.330051`).
- **Theorem 2 (SymPy + 80-dps `mpmath`):** Exact closed-form $s$-averaged IR constants `delta_1 = -0.05057479142057248...` and `delta_2 = 0.003696742577556040...` (reducing RD IR-tail error at `k/k_* = 10^-3, Delta = 0.2` from **`7.864e-3`** to **`8.829e-6`**, an `891x` improvement!), exact flat-spectrum `x_c^2 <P_h>/A^2 = 19.733039` (C++ `19.733431`), and AM–GM universal slope floor `n_GW,min(Delta=0) = 2.363499`.
- **Theorem 3 (KKT quartic + shutoff):** Nonlinear Type-I compaction boost `1.9401x` in `A_zeta`, exact monochromatic shutoff `f_NL < -2.7802` (`C_th = 0.54`), exact degree-4 KKT stationarity proving finite negative-`f_NL` saturation `lim Q_min = kappa/(1-gamma_cr)`, and HYK QCD drop `-5.075%` (`w = 0.23`).
- **Primary-literature checks:** Verified **`12.742x`** discrepancy in printed `arXiv:2306.17149v3` Eq. (11) vs. exact entropy conservation (`1.0066e-8` vs. `7.9e-10`), four typos/omissions in `arXiv:2306.17149v3` SM Eq. (S2b), and minor `h^-1` vs. `h^-2` typo in `arXiv:2601.06024v2`.
- **Joint NG15-HD × QCD-crossover × 18 `PBHconstraints` curves:**
  - `Legacy_Gaussian_PS_RD`: `0.652σ / 0.724σ` (`f <= 1` / `obs`) — severely understates tension.
  - `QCD_compaction_TS_MJY` (fiducial threshold stat.): **`1.811σ / 2.337σ`**, `89` grid points in `3σ`, **max allowed `f_PBH = 1.429e-02`** (sweet spot `f_* ≈ 15.8 nHz`, `M ≈ 0.7–1.0 M_sun`, LIGO–OGLE gap!).
  - `QCD_peaks_theory_MJY` (BBKS peak theory): **`2.562σ / 3.163σ`**, **`0`** grid points in `3σ` (`f_PBH = 0`).
  - QCD-minus-RD log-normal shift: `(-0.0587, -0.0271)` at `Delta = 0.2`, reversing sign above `Delta ≈ 0.7`.

## Quick Start / Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B verify.py --tamper-test
```

Expected output of `verify.sh` matches `check_output.txt` byte-for-byte.

## Repository Layout

- `proof.md` — Complete mathematical proofs, forensic audit, literature checks, and joint inference tables.
- `solve_fixed.cpp.gz` — Repaired portable C++17 + OpenMP solver (Apache-2.0; lossless `gzip -9 -n`).
- `verify.sh`, `verify.py` — Standalone deterministic verifier + 14-vector `--tamper-test` suite.
- `summary.json`, `manifest.json`, `check_output.txt` — Canonical summary, SHA-256 inventory, expected verifier output.
- `log.md`, `trace/events.jsonl` — Chronological lab log and sanitized AI trajectory trace.
- `archive/` — Original `PC-003182` `problem.json`, `README.md`, `solve.cpp`, and lossless `results_0..3.json.gz`. The original Slurm submission script and 0-byte Slurm logs are omitted to avoid publishing cluster account/path metadata (original compute parameters: 4-task array `t=0..3`, 128 OpenMP threads, 1 h walltime limit).
- `data/` — `archive_manifest.json`, `archive_audit.json`, `theorems_cert.json`, `replay_summary.json`, `sigw_rd_master.json`, `pbh_grid.json`, `joint_analysis.json`, `ng15_hd14_kde.npz` (CC BY 4.0, DOI `10.5281/zenodo.21844115`), and `pbh_constraints/` (MIT License, `vianvask/PBHconstraints`).

## License

Code under **Apache-2.0**; text, proofs, and derived data tables under **CC BY 4.0**; third-party data files retain their original licenses (see `LICENSE`).
