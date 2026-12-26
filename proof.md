# PC-003182: Forensic Audit, Exact Analytical Theorems, QCD-Crossover Joint PTA/PBH Inference, and Repaired C++17 Solver

**Status / Claim type:** `partial result`

This document accompanies a self-contained verification package for **PC-003182** (*"Can the scalar perturbations behind a nanohertz background also make primordial black hole dark matter?"*).

---

## 1. Scope and Honest Boundary

We do **not** claim to close the full open problem `PC-003182` as stated in `arXiv:2609.29078v1` (Sec. VI, Conclusions). Specifically, the following remain open outside this submission:
1. A nonperturbative, ambiguity-free resolution of peak theory versus threshold statistics (and exact profile-dependent collapse thresholds beyond the spherical approximation) across the QCD crossover.
2. Full time-domain pulsar-timing MCMC including pulsar-intrinsic noise covariances and an astrophysical supermassive black-hole binary (SMBHB) foreground marginalization (here we use the public NANOGrav 15-year Hellings–Downs 14-frequency free-spectrum KDE likelihood, DOI `10.5281/zenodo.21844115`).
3. Finite-width third-order induced gravitational waves (extending `arXiv:2603.05191v2`, which settled the monochromatic benchmark with CMB+BAO) and full primordial non-Gaussianity (NG) inference across the entire `(A_zeta, f_*, Delta)` cube.
4. Nonlinear merger-rate-integral LVK binary-PBH likelihoods (we apply the Carr et al. 2017 linear extended-mass-function bound across 18 observational curves from `vianvask/PBHconstraints`, MIT License, and flag this caveat explicitly).
5. Early-universe `mu`-distortion limits (`COBE/FIRAS`) at `k ~ 1–10^4 Mpc^-1` for ultra-broad spectra (`Delta >= 1.5`).

What this submission **rigorously establishes** is:
- A complete line-by-line forensic audit of the archived `PC-003182` benchmark (`archive/solve.cpp` and all `32,768` rows of `archive/results_0..3.json.gz`), cataloging **11 concrete defects**.
- **Three rigorously proved theorems (Theorems 1–3)** with SymPy symbolic identities, 80-dps `mpmath` checks, and `python-flint` Arb/Krawczyk interval certifications.
- **Two verified literature discrepancies** found directly in primary arXiv LaTeX sources (`arXiv:2306.17149v3` Eq. (11) `12.742x` prefactor discrepancy vs. first-principles entropy conservation, and SM Eq. (S2b) four typos/omissions; plus the minor prose typo `Omega_DM ≈ 0.12 h^-1` vs. `h^-2` in `arXiv:2601.06024v2`).
- A **repaired, portable, self-contained C++17 + OpenMP solver (`solve_fixed.cpp.gz`)** with machine-precision replay convergence (`<= 9.275e-16`), exact 2D Kohri–Terada RD SIGW kernel (`x_c^2 <P_h>/A^2 = 19.733431`, convergence `1.940e-4`), lattice-QCD thermodynamics (Borsanyi et al. 2016 Table S2), and a **7-variant PBH collapse/profile/threshold study**.
- A **joint finite-width log-normal inference** combining the official NANOGrav 15-year HD 14-frequency KDE likelihood, both exact RD and tabulated QCD-crossover SIGW kernels (`arXiv:2609.29078v1` `kernels_ng15.npz`), extended-mass-function microlensing/GW/accretion limits (`arXiv:2601.06024v2`), and non-Gaussianity sensitivity (`f_NL = -1, -2`, curvaton `r_dec = 0.9`, quasi-inflection-point `beta = 3`).

---

## 2. Forensic Audit of the Precomputed Archive (`archive/solve.cpp`, `32,768` rows)

The archived solver draws `u, v ~ U(0, 1)` from `mt19937_64(((uint64_t)3182 << 32) + ((uint64_t)t << 24) + i)` for `t in {0, 1, 2, 3}`, `i in {0, ..., 8191}` (`32,768` total rows), with `a = 0.25 + 0.25*t`, `P = 0.003 + 0.12*u`, `th = 0.4 + 0.13*v`, and evaluates a `N = 65,536`-point uniform midpoint rule on `[-7, 7]`:
$$H = \int_{-7}^{7} p(x)^2\,dx, \qquad M = \frac{16}{81} \int_{-7}^{7} e^{4x} e^{-e^{2x}} p(x)\,dx, \qquad p(x) = P e^{-x^2/(2a^2)},$$
$$r = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\theta}{\frac{4}{9}\sqrt{P}\sqrt{2}}\right), \qquad s_1 = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\theta}{\sqrt{2M}}\right).$$

### 2.1 Eleven Cataloged Defects (`D1`–`D11`)

| ID | Defect | Quantitative impact |
|---|---|---|
| D1 | **Missing log-normal normalization** `1/(sqrt(2*pi)*a)` in `p(x)` | Integrated power is `sqrt(2*pi)*a*P` (`0.6267 P` at `a=0.25` to `2.5066 P` at `a=1.00`; exact `4x` drift). Flips `s_1 > 10^-10` classification on **`11,391 / 32,768` (`34.8%`)** rows; median `s_1,unnorm / s_1,norm` swings from **`3.337e-7`** (`a=0.25`) to **`3.374e+12`** (`a=1.00`), a **`10^19`-fold** distortion. |
| D2 | **Missing `exp(-1)` and normalization in `r`** | Uses `sigma_ref = (4/9)*sqrt(P)` instead of `(4/9)*sqrt(A*e^-1)` in the narrow limit (`e = 2.7182818` variance inflation even after normalization). In the archive, **`32,768 / 32,768` (`100%`)** rows satisfy `r > s_1`. |
| D3 | **Omitted radiation transfer function** `T(kR/sqrt(3))` | Suppresses variance by `T(1/sqrt(3))^2 = 0.9352` at `kR = 1` and much more sharply for high-`k` modes (`T(x_m/sqrt(3))^2 = 0.5937` at `x_m = 2.7437`). |
| D4 | **Window/threshold incompatibility** | Pairs a Gaussian window `W^2 = exp(-k^2)` with real-space top-hat threshold range `th in [0.40, 0.53]` (contradicting Young 2019; Theorem 1 proves a **`17.5538x`** variance mismatch with `T`, **`27.6496x`** without `T`). |
| D5 | **Hard-coded RD prefactor `4/9` and fixed `R = 1/k_*`** | Omits QCD crossover `w(T), c_s^2(T), Phi(T) = 3(1+w)/(5+3w)`, threshold softening `C_th(M_H)`, and shape-dependent compaction-peak optimization `r_m(Delta)`. |
| D6 | **Omitted nonlinear curvature–density relation** | Omits `C = C_1 - C_1^2/(4*Phi)` (intrinsic NG even for Gaussian `zeta`; Theorem 3 proves a **`1.9401x`** amplitude boost at `C_th = 0.54`). |
| D7 | **Omitted PS factor of 2, critical collapse, and redshift dilution** | Replaces `f_PBH = Omega_DM^-1 int dln M_H beta(M_H) (3/4) T_k (g_rho/g_s) (s_0/rho_c)` (a `~3.8e8` amplification at `M_H = 1 M_sun`) and `M = K M_H (C - C_th)^gamma` with raw `tail(th/sqrt(M))`. |
| D8 | **Un-convolved SIGW proxy `H = int p^2 dx`** | Replaces exact 2D Kohri–Terada kernel + `c_g(T) Omega_r0 h^2 / 24` + QCD crossover transfer function + frequency mapping `f(k)` with a flat `P^2 a sqrt(pi)`. |
| D9 | **Truncation, missed closed form, and `setprecision(11)`** | Computes `H` numerically instead of exact `P^2 a sqrt(pi)`, truncates at `|x| = 7` (`erfc(7) = 4.1838e-23` at `a=1`), prints only 11 digits (`max H rel err = 1.152e-10`, `max M rel err = 7.549e-11`, `max r rel err = 2.487e-9`, `max s_1 rel err = 7.358e-9` above `10^-290`), and underflows `s_1 = 0` on `35` rows (`a = 0.25`). |
| D10 | **Dead code and coupled RNG** | `sig = 0.04 + 0.12*u` is computed, passed to `r = tail(th/sig)`, and immediately overwritten on line 23 (exact Pearson correlation `r(P, sig) = 1.0`); `normal_distribution G()` is unused. |
| D11 | **Zero scale/observational confrontation** | Omits peak scale `k_*` (frequency `f_*` / horizon mass `M_H`), PTA likelihood, DM density limit, microlensing bounds, and LVK GW merger bounds. |

### 2.2 Per-Shard Audit Summary

| Shard | `a` | `sqrt(2*pi)*a` | Exact `I_unnorm` | Exact `I_norm` | Max `H` err | Max `M` err | `s_1=0` | `10^-10` flips | Med `s_1,un / s_1,no` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.25 | 0.626657 | 0.043863224402 | 0.069995579075 | `1.152e-10` | `6.767e-11` | 35 | 2556 | `3.337e-07` |
| 1 | 0.50 | 1.253314 | 0.071729286511 | 0.057231690264 | `9.200e-11` | `7.549e-11` | 0 | 1294 | `4.307e+02` |
| 2 | 0.75 | 1.879971 | 0.084054280308 | 0.044710408351 | `8.499e-11` | `7.162e-11` | 0 | 3365 | `8.487e+07` |
| 3 | 1.00 | 2.506628 | 0.089771169788 | 0.035813515190 | `8.757e-11` | `6.511e-11` | 0 | 4176 | `3.374e+12` |

All `32,768` rows have `u, v in [0, 1)` (`out_of_range_uv = 0`).

---

## 3. Rigorous Theorems and High-Precision Certifications

### Theorem 1 (Exact Archived Closed Forms, Lambert-$W$ Strict Log-Concavity, and Window Equivalence)

Let $a > 0$ and $P > 0$. Define the unnormalized and normalized Gaussian-window integrals
$$H(P, a) = \int_{-\infty}^{\infty} P^2 e^{-x^2/a^2}\,dx, \qquad I_{\mathrm{un}}(a) = \frac{16}{81}\int_{-\infty}^{\infty} e^{g_a(x)}\,dx, \qquad I_{\mathrm{norm}}(a) = \frac{I_{\mathrm{un}}(a)}{\sqrt{2\pi}\,a},$$
where $g_a(x) = 4x - e^{2x} - x^2/(2a^2)$. Then:
1. **Exact diagnostic and truncation bound:** $H(P, a) = P^2 a \sqrt{\pi}$, and for any symmetric cutoff $L > 0$,
   $$0 < H(P, a) - \int_{-L}^{L} P^2 e^{-x^2/a^2}\,dx = P^2 a \sqrt{\pi}\,\operatorname{erfc}(L/a).$$
   At $L = 7$: $\operatorname{erfc}(7/a) = 6.563\times 10^{-343}$ ($a=0.25$), $3.037\times 10^{-87}$ ($a=0.50$), $8.852\times 10^{-40}$ ($a=0.75$), and $4.184\times 10^{-23}$ ($a=1.00$).
2. **Strict log-concavity and exact Lambert-$W$ peak:** Since $g_a''(x) = -4 e^{2x} - a^{-2} < 0$ for all $x \in \mathbb{R}$, $e^{g_a(x)}$ is strictly log-concave and possesses a unique global maximizer $x_0(a)$ solving $4 - 2e^{2x_0} - x_0/a^2 = 0$, given in closed form by
   $$x_0(a) = 4a^2 - \frac{1}{2} W_0\!\left(4a^2 e^{8a^2}\right).$$
   *Proof:* Rearranging gives $2x_0 + 4a^2 e^{2x_0} = 8a^2$. Setting $y = 4a^2 e^{2x_0} > 0$, we have $2x_0 = 8a^2 - y$, hence $y e^y = 4a^2 e^{8a^2}$, so $y = W_0(4a^2 e^{8a^2})$ by uniqueness on $(0, \infty)$. $\square$
3. **Narrow limit and sharp global upper bound:** As $a \to 0^+$, $I_{\mathrm{norm}}(a) \to \frac{16}{81} e^{-1} = 0.0726675439350\ldots$ (proving that `archive/solve.cpp`'s `r` omits both $\sqrt{2\pi}a$ and $e^{-1}$). For every $a > 0$,
   $$I_{\mathrm{norm}}(a) < \frac{16}{81} \sup_{k > 0} k^4 e^{-k^2} = \frac{64}{81} e^{-2} = 0.1069315818165\ldots$$
   attained uniquely at $k = \sqrt{2}$.
4. **Monochromatic top-hat versus Gaussian compaction variance:** For $\mathcal{P}_\zeta(k) = A\,\delta(\ln(k/k_*))$, the linear compaction function $\mathcal{C}_l(r) \propto r^2 W_{\mathrm{TH}}(k_* r) = 3(\sin x - x\cos x)/(k_* x)$ ($x = k_* r$) is maximized at the smallest positive root $x_m$ of $(x^2 - 1)\sin x + x\cos x = 0$. By `python-flint` 80-dps Krawczyk interval Newton verification,
   $$x_m = 2.7437072699922693825611220811203071\ldots \quad (\text{rad} = 1.080\times 10^{-80},\; \text{strict containment} = \mathrm{True}).$$
   At $x_m$, $W_{\mathrm{TH}}(x_m) = 0.4236637632417\ldots$, $T_{\mathrm{RD}}(x_m) = 0.7705412425080\ldots$, $T_{\mathrm{RD}}(1) = 0.9670610517788\ldots$, so the variance ratios are
   $$\frac{x_m^4 W_{\mathrm{TH}}(x_m)^2}{e^{-1}} = 27.649560, \qquad \frac{x_m^4 W_{\mathrm{TH}}(x_m)^2 T_{\mathrm{RD}}(x_m)^2}{e^{-1} T_{\mathrm{RD}}(1)^2} = 17.553843.$$
   In the Musco et al. (2021) / Escrivà–Germani–Sheth (2020) prescription (`arXiv:2306.17149v3` SM Eq. (S4)–(S6)), since $x_m \cos x_m / \sin x_m = 1 - x_m^2$, the monochromatic shape parameter satisfies $F(\alpha_s)[1+F(\alpha_s)]\alpha_s = x_m^2/2 - 1$, yielding $\alpha_s = 6.3300507057\ldots$ and $\delta_{\mathrm{th}} = 0.5946644788\ldots$ (continuously matched by our C++ solver at $\Delta = 0.1$: $\alpha_s = 6.0748$, $\delta_{\mathrm{th}} = 0.5926$).

*Krawczyk certification of $x_0(a)$ (80 dps, strict containment True for all four shards):*
- $a=0.25$: $x_0 = 0.097949495943415833\ldots$ (rad `3.854e-82`, $|x_0^{\mathrm{Kraw}} - x_0^W| = 4.473\times 10^{-37}$)
- $a=0.50$: $x_0 = 0.221427200501194291\ldots$ (rad `7.310e-82`, diff `1.419e-37`)
- $a=0.75$: $x_0 = 0.280099898065027730\ldots$ (rad `1.156e-81`, diff `4.590e-36`)
- $a=1.00$: $x_0 = 0.306688191962679538\ldots$ (rad `1.467e-81`, diff `1.282e-36`)

---

### Theorem 2 (Exact RD SIGW IR Tail, Finite-Width Asymptotic Slope Bound, Monochromatic $\Delta = 0$ Scaling, and `arXiv:2306.17149v3` Audit)

In radiation domination ($w = 1/3$), starting from the Kohri–Terada (2018) induced tensor spectrum (`arXiv:2306.17149v3` Eqs. (4)–(6)) for a normalized log-normal spectrum $\mathcal{P}_\zeta(k) = \frac{A_\zeta}{\sqrt{2\pi}\Delta} \exp(-\ln^2(k/k_*)/(2\Delta^2))$, we prove:
1. **Exact $s$-averaged IR constants:** Setting $t = 2q/k \gg 1$ and $g(s) = \ln(1 - s^2/3)$ with normalized weight $w(s) = \frac{15}{8}(1 - s^2)^2$ on $[0, 1]$ ($\int_0^1 (1-s^2)^2 ds = 8/15$), the exact term inside the kernel satisfies
   $$4\left[1 - \frac{1}{2}\ln\frac{t^2}{3 - s^2}\right]^2 = \left[\ln\!\left(\frac{3 k^2}{4 q^2}\right) + 2 + g(s)\right]^2.$$
   Averaging over $s \in [0, 1]$ yields **exactly** $(L_0 + \delta_1)^2 + \delta_2$ where $L_0 = \ln(3k^2/(4q^2)) + 2$ and (certified symbolically in SymPy and to 80 dps in `mpmath`):
   $$\delta_1 = \frac{15}{8}\int_0^1 (1-s^2)^2 \ln\!\left(1 - \frac{s^2}{3}\right)ds = -\frac{46}{15} + \ln\!\left(\frac{2}{3}\right) + \frac{3\sqrt{3}}{2}\ln\!\left(\frac{\sqrt{3}+1}{\sqrt{3}-1}\right) = -0.05057479142057248\ldots,$$
   $$\delta_2 = \frac{15}{8}\int_0^1 (1-s^2)^2 g(s)^2\,ds - \delta_1^2 = 0.003696742577556040\ldots$$
2. **Exact log-normal IR asymptotic formula:** Completing the square in $-x^2/\Delta^2 - 3x = -\Delta^{-2}(x + 3\Delta^2/2)^2 + 9\Delta^2/4$ ($x = \ln(q/k_*)$) yields
   $$\frac{h^2\Omega_{\mathrm{GW}}^{\mathrm{LN}}(k \ll k_*)}{c_g\,\Omega_{r,0} h^2\,A_\zeta^2\,(k/k_*)^3} \sim \frac{2}{5\sqrt{\pi}\,\Delta}\,e^{9\Delta^2/4}\left[\pi^2 + 2\Delta^2 + \left(\ln\frac{3k^2}{4k_*^2} + 2 + 3\Delta^2 + \delta_1\right)^2 + \delta_2\right].$$
   Direct comparison against the full 2D Kohri–Terada integral gives:
   - $k/k_* = 10^{-3}, \Delta = 0.2$: Theorem 2 relative error **`8.829e-6`** versus **`7.864e-3`** omitting $(\delta_1, \delta_2)$ (**`891x` improvement**).
   - $k/k_* = 10^{-3}, \Delta = 0.4$: Theorem 2 relative error **`1.255e-5`** versus **`8.057e-3`** omitting $(\delta_1, \delta_2)$ (**`642x` improvement**).
   - $k/k_* = 10^{-2}, \Delta = 0.2$: Theorem 2 relative error **`9.087e-4`** versus **`1.066e-2`** omitting $(\delta_1, \delta_2)$.
   At $t = 10^8$, the exact $s$-integral matches Theorem 2 to `0.000e+00` (within 80-dps rounding), whereas replacing $\ln(3-s^2)$ by $\ln 3$ incurs `2.969e-3` error.
3. **Asymptotic finite-width $k^3$ IR slope bound (strictly $\Delta > 0$, $k \ll \min(\Delta, e^{-3\Delta^2/2})\,k_*$) vs. monochromatic $\Delta = 0$ scaling:** Differentiating the **finite-width $k^3$ asymptote** (Part 2) w.r.t. $\ln k$ with $L = \ln(3k^2/(4k_*^2)) + 2 + 3\Delta^2 + \delta_1$ and $c = \sqrt{\pi^2 + 2\Delta^2 + \delta_2}$ gives
   $$n_{\mathrm{GW}}(k) = \frac{d\ln\Omega_{\mathrm{GW}}}{d\ln k} = 3 + \frac{4L}{L^2 + c^2} \ge 3 - \frac{2}{c}$$
   by AM–GM ($L^2 + c^2 \ge 2|L|c$, equality at $L = -c$). **Important range of validity (revision 1):** this lower bound applies **only** to the finite-width $k^3$ asymptotic regime ($\Delta > 0$ with $k \ll \Delta\,k_*$ and $k \ll k_* e^{-3\Delta^2/2}$ so that $\lvert\ln(u/v)\rvert \simeq (k/q)s \ll \Delta$ across $s \in [0, 1]$ and the saddle $q_{\mathrm{peak}} = k_* e^{-3\Delta^2/2}$ lies far above $k$). In that limit:
   - $\Delta \to 0^+$ (with $k \ll \Delta k_*$): $n_{\mathrm{GW},\min}^{\mathrm{asym}} = 2.363499$ (vs. `2.363380` without $\delta_2$),
   - $\Delta = 0.4$: $n_{\mathrm{GW},\min}^{\mathrm{asym}} = 2.373570$,
   - $\Delta = 1.0$: $n_{\mathrm{GW},\min}^{\mathrm{asym}} = 2.419577$.

   **It does *not* apply at $\Delta = 0$ (monochromatic spectrum) or for $k \gtrsim \Delta\,k_*$.** At $\Delta = 0$ exactly, the radiation-era Kohri–Terada spectrum is
   $$\frac{\Omega_{\mathrm{GW}}^{\mathrm{mono}}(x)}{c_g \Omega_{r,0} A_\zeta^2} = \frac{3}{512}\,x^2 (4 - x^2)^2 (2 - 3x^2)^2 \left[\left(-4 + (2-3x^2)\ln\left\lvert 1 - \frac{4}{3x^2}\right\rvert\right)^2 + \pi^2 (2-3x^2)^2 \Theta\!\left(\frac{2}{\sqrt{3}} - x\right)\right]$$
   ($x = k/k_*$), which scales as $k^2 \ln^2 k$ in the IR ($x \ll 1$) with logarithmic slope $n_{\mathrm{GW}}(x) \simeq 2 + 4L_m/(L_m^2 + \pi^2) < 2$ ($L_m = \ln(3x^2/4) + 2$), approaching $2$ logarithmically from below (`scripts/theorems_cert.py`):

   | $k/k_*$ | Exact $\Delta = 0$ $n_{\mathrm{GW}}$ | Small-$x$ asym. | $\Delta=0.05$ ($k/\Delta k_*$) | $\Delta=0.20$ | $\Delta=0.40$ | $\Delta=1.00$ |
   |---:|---:|---:|---:|---:|---:|---:|
   | `0.09` | — | — | `2.0369` (`1.80`, fails) | `2.2141` (`0.45`, fails) | `2.1801` (`0.23`, fails) | `1.6471` (`0.09`, fails) |
   | `0.01` | **`1.544707`** | `1.546193` | `2.5437` (`0.20`, ok) | `2.5420` (`0.05`, ok) | `2.5274` (`0.025`, ok) | `2.4014` (`0.01`, fails $2.420$) |
   | `0.001` | **`1.690356`** | `1.690370` | `2.6913` (`0.02`, ok) | `2.6890` (`0.005`, ok) | `2.6812` (`0.0025`, ok) | `2.6168` (`0.001`, ok) |
   | `1e-4` | `1.768773` | `1.768774` | — | — | — | — |
   | `1e-6` | `1.847906` | `1.847906` | — | — | — | — |

   (Also at $\Delta = 0$: `x = 0.1` gives `1.210049` and `x = 0.05` gives `1.353865`.) Consequently, only **broad** spectra deep in the $k^3$ asymptotic regime ($k \ll \min(\Delta, e^{-3\Delta^2/2})\,k_*$) are bounded above $2.36$–$2.42$; **narrow or monochromatic** spectra ($k \gtrsim \Delta k_*$, including $\Delta = 0$) naturally achieve $n_{\mathrm{GW}} \approx 1.54$–$1.85$, squarely inside the NANOGrav 15-year $1\sigma$ slope interval `[1.3, 2.4]`.
4. **Scale-invariant RD benchmark:** Evaluating the full 2D Kohri–Terada integral yields $x_c^2 \overline{\mathcal{P}_h}/A_\zeta^2 = 19.733039052654615$ ($\Omega_{\mathrm{GW}}/(c_g \Omega_r A_\zeta^2) = 0.8222099605272756$), verified independently by our C++ solver (`19.7334307449`) and consistent with `arXiv:2609.29078v1` (`19.7`).

### 3.1 Verified Primary-Literature Discrepancies

1. **`arXiv:2306.17149v3` SM Eq. (S2b) (lines 540–543 of `Full.tex`):** Four defects noted: (i) prints `\Omega^{\rm PL}` instead of `\Omega^{\rm LN}`; (ii) omits $A_\zeta^2 / k_*^3$ (sets $A_\zeta = k_* = 1$); (iii) mixes `\sigma` inside the brackets with `\Delta` outside; (iv) replaces $\ln(3 - s^2)$ with $\ln 3$ in Eq. (S1), omitting $(\delta_1, \delta_2)$.
2. **`arXiv:2306.17149v3` Eq. (11) (lines 387–398 of `Full.tex`):** Prints
   $$f_{\mathrm{PBH}} = \frac{1}{\Omega_{\mathrm{DM}}} \int d\ln M_H \left(\frac{M_H}{M_\odot}\right)^{-1/2} \left(\frac{g_*}{106.75}\right)^{3/4}\left(\frac{g_{*s}}{106.75}\right)^{-1} \frac{\beta(M_H)}{7.9\times 10^{-10}}.$$
   At $M_H = 1\,M_\odot$ and $g_* = g_{*s} = 106.75$ ($T_k = 0.218082$ GeV, $s_0/\rho_c = 6.07382\times 10^8\,\mathrm{GeV}^{-1}$ with $h=0.674, T_0=2.7255$ K, $g_{s,0}=3.931, \Omega_\gamma h^2 = 2.4728\times 10^{-5}$), exact entropy conservation gives
   $$\frac{\Omega_{\mathrm{PBH}}}{\beta} = \frac{3}{4} T_k \frac{g_\rho(T_k)}{g_s(T_k)} \frac{s_0}{\rho_c} = 9.9344\times 10^7 \qquad \left(1/\text{factor} = 1.0066\times 10^{-8}\right),$$
   agreeing with `arXiv:2603.05191v2` Eq. (27) (`1.0104e8`) and `arXiv:2205.13540` Eq. (3.11) (`~1.05e8`). By contrast, the printed `arXiv:2306.17149v3` formula gives $1/(7.9\times 10^{-10}) = 1.2658\times 10^9$ (**`12.742x` larger**; `f_PBH/beta = 4.795e9` vs. exact `3.763e8`). Because $\beta$ depends exponentially on $1/A_\zeta$, this changes $A_\zeta(f_{\mathrm{PBH}} = 1)$ only weakly (`~1–2%`), and our solver strictly uses the exact entropy-conservation formula.
3. **`arXiv:2601.06024v2` Sec. 2 (line following Eq. (1)):** Minor prose typo prints $\Omega_{\mathrm{DM}} \approx 0.12 h^{-1}$ instead of $0.12 h^{-2}$.

---

### Theorem 3 (Type-I Nonlinear Compaction Bound, KKT Quartic Negative-$f_{\mathrm{NL}}$ Theorem, and HYK QCD Drop)

1. **Type-I nonlinear compaction threshold boost:** For $\mathcal{C}(\mathcal{C}_1) = \mathcal{C}_1 - \mathcal{C}_1^2/(4\Phi)$ with $\Phi = \frac{3(1+w)}{5+3w}$, the maximum over $\mathbb{R}$ is $\mathcal{C}_{\max} = \Phi$ at $\mathcal{C}_1 = 2\Phi$. Hence Type-I collapse ($\mathcal{C}_1 < 2\Phi$ and $\mathcal{C} > \mathcal{C}_{\mathrm{th}}$) requires $\mathcal{C}_{\mathrm{th}} < \Phi$ and holds iff $\mathcal{C}_1 \in (\mathcal{C}_{1,-}, 2\Phi)$ with
   $$\mathcal{C}_{1,-} = 2\Phi\left(1 - \sqrt{1 - \frac{\mathcal{C}_{\mathrm{th}}}{\Phi}}\right) > \mathcal{C}_{\mathrm{th}}.$$
   In RD ($\Phi = 2/3$) at $\mathcal{C}_{\mathrm{th}} = 0.54$, $\mathcal{C}_{1,-}/\mathcal{C}_{\mathrm{th}} = 1.392864$, boosting the required variance $A_\zeta$ by $(\mathcal{C}_{1,-}/\mathcal{C}_{\mathrm{th}})^2 = \mathbf{1.940071}$ before any tail adjustment.
2. **Monochromatic Type-I shutoff under quadratic NG:** For $\zeta = \zeta_G + F_{\mathrm{NL}} \zeta_G^2$ ($F_{\mathrm{NL}} = \frac{3}{5} f_{\mathrm{NL}}$) and a monochromatic spectrum ($\gamma_{cr} = 1$), $\mathcal{C}_G = -2\Phi r_m \zeta_G'$ satisfies the exact identity $W_{\mathrm{TH}}(x_m) / W_s(x_m) = 3$, hence $\sigma_c/\sigma_r = 2\Phi x_m^2 = 10.037238\ldots$ (RD). Thus $\mathcal{C}_1 = 2\Phi x_m^2 \zeta_G (1 + 2 F_{\mathrm{NL}} \zeta_G)$ achieves global maximum $\Phi x_m^2 / (-4 F_{\mathrm{NL}})$ for $F_{\mathrm{NL}} < 0$, so **no Type-I collapse exists** whenever
   $$F_{\mathrm{NL}} < -\frac{\Phi x_m^2}{4\,\mathcal{C}_{1,-}} \iff f_{\mathrm{NL}} < -\frac{5\Phi x_m^2}{12\,\mathcal{C}_{1,-}}.$$
   In RD: $f_{\mathrm{NL}} < \mathbf{-2.780164}$ at $\mathcal{C}_{\mathrm{th}} = 0.54$, and $f_{\mathrm{NL}} < \mathbf{-3.136637}$ at $\mathcal{C}_{\mathrm{th}} = 0.50$.
3. **Finite-width KKT quartic theorem and non-monotonic $f_{\mathrm{NL}} < 0$ saturation:** For any finite-width spectrum ($\gamma_{cr} \in (-1, 1)$), writing $x = \mathcal{C}_G/\sigma_c$, $y = \zeta_G/\sigma_r$, $c = \mathcal{C}_{1,-}/\sigma_c$, and $\alpha = 2 F_{\mathrm{NL}} \sigma_r$, minimizing the bivariate Gaussian action $Q(x, y) = \frac{x^2 - 2\gamma_{cr} x y + y^2}{2(1 - \gamma_{cr}^2)}$ along the Type-I boundary $x(1 + \alpha y) = c$ eliminates $x = c/(1 + \alpha y)$ and yields the **exact degree-4 stationarity equation** (verified symbolically in SymPy to $10^{-50}$):
   $$\alpha^3 y^4 + 3\alpha^2 y^3 + 3\alpha y^2 + (1 - \gamma_{cr} c \alpha) y - (\gamma_{cr} c + \alpha c^2) = 0.$$
   At fixed total curvature variance $\operatorname{Var}(\zeta) = \sigma_r^2 + 2 F_{\mathrm{NL}}^2 \sigma_r^4 = A_\zeta$ (with $\sigma_r = r_\sigma \sigma_G, \sigma_c = c_\sigma \sigma_G$), letting $|F_{\mathrm{NL}}| \to \infty$ gives $\sigma_G \sim (A_\zeta / (2 F_{\mathrm{NL}}^2))^{1/4}$, so $c / |\alpha| \to \kappa \equiv \mathcal{C}_{1,-} / (r_\sigma c_\sigma \sqrt{2 A_\zeta}) = \mathrm{const}$ while $|\alpha|, c \to \infty$. Consequently, the anti-correlated branch ($x > 0, y < 0$ for $F_{\mathrm{NL}} < 0$) remains accessible for every $\gamma_{cr} < 1$, and by AM–GM:
   $$\lim_{F_{\mathrm{NL}} \to -\infty} Q_{\min} = \frac{\kappa}{1 - \gamma_{cr}} > \frac{\kappa}{1 + \gamma_{cr}} = \lim_{F_{\mathrm{NL}} \to +\infty} Q_{\min}.$$
   For the benchmark $(A_\zeta = 0.04, \gamma_{cr} = 0.85, r_\sigma = 0.78, c_\sigma = 0.52)$, $Q_{\min}$ surges from `8.1430` ($f_{\mathrm{NL}} = +1.25$) and `26.1522` ($f_{\mathrm{NL}} = 0$) to a **finite maximum `92.7207` at $f_{\mathrm{NL}} = -0.50$**, flips to the negative-$\zeta_G$ branch (`89.5808` at $f_{\mathrm{NL}} = -1.00$, `69.8719` at $f_{\mathrm{NL}} = -2.00$), and relaxes toward the exact asymptote $\kappa/(1-\gamma_{cr}) = 43.7088$ (`41.3937` at $f_{\mathrm{NL}} = -20.00$), analytically explaining the non-monotonic turnaround in `arXiv:2306.17149v3` Fig. S3.
4. **Harada–Yoo–Kohri (2013) analytic QCD drop:** Evaluating $\delta_c(w) = \frac{3(1+w)}{5+3w}\sin^2\!\left(\frac{\pi\sqrt{w}}{1+3w}\right)$ gives $\delta_c(1/3) = 0.413540$, $\delta_c(0.30) = 0.407136$, and $\delta_c(0.23) = 0.392553$ — a **`-5.075%`** drop from $w$ alone (complementing the larger `8%–10%+` drop reported in numerical relativity with $c_s^2(T)$ by `arXiv:2303.07980v2`).

---

## 4. Repaired C++17 Solver and Convergence Verification (`solve_fixed.cpp.gz`)

`solve_fixed.cpp.gz` is a dependency-free C++17 + OpenMP solver with three modes:
1. **`replay`:** Replays all `32,768` archived rows with exact `H = P^2 a sqrt(pi)` and Lambert-$W$-centered composite Gauss–Legendre quadrature (`GL16`, `GL64`, `GL128`). Maximum relative discrepancy `GL64` vs. `GL128` across all four shards is **`9.275e-16`** (`4.746e-16` to `9.275e-16`, machine epsilon); physical normalized Gaussian+`T` variance converges to `1.975e-15`.
2. **`sigw_grid`:** Evaluates the exact 2D Kohri–Terada RD SIGW master curve across `121` values of $\log_{10}(f/f_*) \in [-4, 2]$ and `20` widths $\Delta \in [0.1, 2.0]$ with resonance clustering around $t = \sqrt{3}$ (`GL24 × GL16` vs. `GL16 × GL12`). Reproduces flat-spectrum $x_c^2 \overline{\mathcal{P}_h}/A_\zeta^2 = \mathbf{19.733431}$ with `max_conv_err = 1.940e-4` (stored in field `max_conv_err_gl16_12_vs_gl10_8` from the initial grid key; interpolation vs. direct 2D C++ NG15 evaluations achieves `5.520e-3`).
3. **`pbh_grid`:** Evaluates Borsanyi et al. (2016) Table S2 natural cubic-spline thermodynamics ($g_\rho, g_s, w, c_s^2, k(T), M_H(T), c_g(T)$), exact compaction-peak $x_m(\Delta)$ (note: for ultra-broad $\Delta \ge 1.9$, our search bracket caps at $x_m = 12.0$, well outside the minimum-tension band $\Delta \in [0.1, 1.0]$), Musco (2021) $\alpha_s(\Delta)$ and EGS $\delta_{\mathrm{th,RD}}(\Delta)$, exact QCD Jacobian $|d\ln M_H / d\ln k_H|$, and **7 PBH collapse/profile/threshold variants** across `61 × 20` points ($\log_{10}(f_*/\mathrm{Hz}) \in [-8.6, -5.6]$, $\Delta \in [0.1, 2.0]$), plus extended mass functions $\psi(\log_{10} M)$ and exact 2D $(\mathcal{C}_G, \zeta_G)$ non-Gaussianity sensitivity at $\Delta = 0.4$.

---

## 5. Joint NG15-HD × QCD-Crossover × Observational PBH Inference

We evaluate the official **NANOGrav 15-year 14-frequency Hellings–Downs free-spectrum KDE** (`zenodo.org/records/21844115`, CC BY 4.0, $T_{\mathrm{obs}} = 16.0298$ yr) using the exact relation $\Omega_{\mathrm{GW}}(f_i) h^2 = \frac{8\pi^4}{H_{100}^2} T_{\mathrm{obs}} f_i^5 \rho_i^2$ over `147,620` parameter points: $\log_{10} A_\zeta \in [-2.6, -0.2]$ (`121` pts), $\log_{10}(f_*/\mathrm{Hz}) \in [-8.6, -5.6]$ (`61` pts), $\Delta \in [0.1, 2.0]$ (`20` pts).

### 5.1 QCD-Crossover SIGW Kernel Verification and Log-Normal Shift

Cross-checking `kernels_ng15.npz` (`arXiv:2609.29078v1`) revealed the crucial dilution-epoch distinction: `kernels_ng15` stores $x_c^2 \overline{I^2}$ evaluated at $\eta_c = 400/k_i$, so its prefactor is $c_g(\eta_c) \in [0.8087, 0.8406]$ (matching `flat_spectrum.npz` with `0.0000` max relative difference), **not** $c_g(\eta_k)$ at horizon crossing. For the RD baseline, the IR tail normalization is set by $c_g(T_k(f_*))$ (`arXiv:2609.29078v1` Sec. IV.B). At $\Delta = 0.4$, `QCD/RD` spans **`0.357–1.653`** at $f_* = 10$ nHz (`+49%` at `1.98` nHz, `-63%` at `27.7` nHz), **`0.789–1.264`** at $f_* = 31.6$ nHz, **`0.849–0.995`** at $f_* = 100$ nHz, and **`0.926–0.987`** at $f_* = 316$ nHz.

- **Global MAP (RD kernel, NG15-HD):** $\Delta = 0.2$, $\log_{10} f_* = -7.35$, $\log_{10} A_\zeta = -1.30$, $\ln \mathcal{L}_{\max} = 0.9143$ (`0.9138` on the 10,000-pt `ceffyl` grid).
- **Global MAP (QCD kernel, NG15-HD):** $\Delta = 0.2$, $\log_{10} f_* = -7.35$, $\log_{10} A_\zeta = -1.28$, $\ln \mathcal{L}_{\max} = 0.9584$ (`0.9575` on the 10,000-pt `ceffyl` grid).
- **QCD-minus-RD posterior-mean shifts (extending `arXiv:2609.29078v1` from BPL to log-normal):**
  - $\Delta = 0.2$: $\Delta\log_{10} f_* = -0.0587$, $\Delta\log_{10} A_\zeta = -0.0271$, $\Delta\ln\mathcal{L} = +0.0441$.
  - $\Delta = 0.4$: $\Delta\log_{10} f_* = -0.0358$, $\Delta\log_{10} A_\zeta = -0.0129$, $\Delta\ln\mathcal{L} = +0.0020$.
  - $\Delta = 0.7$: $\Delta\log_{10} f_* = -0.0124$, $\Delta\log_{10} A_\zeta = +0.0009$, $\Delta\ln\mathcal{L} = +0.1184$.
  - $\Delta = 1.0$: $\Delta\log_{10} f_* = +0.0094$, $\Delta\log_{10} A_\zeta = +0.0123$, $\Delta\ln\mathcal{L} = +0.1125$.
  - $\Delta = 1.5$: $\Delta\log_{10} f_* = +0.0527$, $\Delta\log_{10} A_\zeta = +0.0313$, $\Delta\ln\mathcal{L} = +0.0401$.

For narrow bumps ($\Delta \lesssim 0.4$), the shift has the same negative sign as `arXiv:2609.29078v1` Eq. (32) (`-0.19, -0.09` for BPL), and smoothly reverses sign above $\Delta \approx 0.7$ where high-frequency suppression outweighs low-frequency enhancement.

### 5.2 Extended-Mass-Function Observational Limits (`PBHconstraints`, MIT)

Applying the Carr et al. (2017) bound $\int \psi(\ln M)/f_{\max,c}(M)\,d\ln M \le 1$ across 18 curves (`EROS`, `MACHO`, `OGLE`, `OGLEhc`, `SUB`, `Kepler`, `LIGO`, `LIGOlens`, `CMB`, `acc`, `xray`, `Eridanus`, `Segue1`, `WB`, `SNe`, `DynEff`, `Lya`, `LSS`) at $\Delta = 0.4$:
- $\log_{10} f_* \in [-8.6, -8.0]$ ($M \gtrsim 1\,M_\odot$): **LVK GW mergers (`LIGO`)** dominate, giving $f_{\mathrm{PBH},\max} = 1.58\times 10^{-4}$ to $1.98\times 10^{-3}$.
- $\log_{10} f_* \in [-7.7, -7.1]$ ($M \in [0.02, 0.5]\,M_\odot$): **`OGLE`** microlensing dominates, giving $f_{\mathrm{PBH},\max} = 1.50\times 10^{-2}$ down to $7.20\times 10^{-3}$.
- $\log_{10} f_* \in [-6.8, -5.6]$ ($M \in [10^{-5}, 10^{-2}]\,M_\odot$): **`OGLEhc`** high-cadence microlensing dominates, giving $f_{\mathrm{PBH},\max} = 6.13\times 10^{-3}$ down to $1.42\times 10^{-3}$.

### 5.3 Global Profile-Likelihood Tensions Across All 7 PBH Variants

Profile tension is $\sigma = \sqrt{2(\ln\mathcal{L}_{\max} - \max_{\log_{10} A \le u}\ln\mathcal{L})}$, strictly maximizing over the **entire** allowed amplitude interval $\log_{10} A \le u$ (revision 1 fixes an earlier script bug that evaluated only on the boundary $\log_{10} A = u$, which caused spurious inversions whenever the unconstrained peak lay below $u$, notably for `Legacy_Gaussian_PS_RD` and `Delta = 0.7`, and also fixes non-uniform first-step trapezoid/linear interpolation on `data/ng15_hd14_kde.npz`). Monotonicity $\sigma_{\mathrm{obs}} \ge \sigma_{f\le 1}$ now holds globally and at every $\Delta$ for all 7 variants and both kernels (asserted in both `scripts/joint_pta_pbh_analysis.py` and `verify.py`). `obs` denotes simultaneous compliance with DM density, microlensing, LVK mergers, and accretion/dynamical limits. `n3s_obs` counts `(Delta, log10 f_*)` grid cells containing at least one `obs`-compliant point within `3 sigma` (`-2 Delta ln L <= 9`).

| PBH model / uncertainty variant | RD kernel: $f\le 1$ / `obs` | QCD kernel: $f\le 1$ / `obs` | `n3s_obs` (QCD) | Max $f_{\mathrm{PBH}}$ in `3σ` (QCD) |
|---|---:|---:|---:|---:|
| `RD_compaction_TS` (pure RD, threshold stat.) | `1.349σ` / `1.827σ` | `1.390σ` / `2.045σ` | 112 | `1.522e-02` |
| `QCD_compaction_TS_HYK` (Borsanyi `w` + HYK) | `1.421σ` / `1.982σ` | `1.444σ` / `2.166σ` | 109 | `1.522e-02` |
| **`QCD_compaction_TS_MJY` (fiducial MJY23 dip)** | `1.699σ` / `2.213σ` | **`1.811σ` / `2.337σ`** | **89** | **`1.429e-02`** |
| `QCD_compaction_TS_MJY_th_m5` (`-5%` threshold) | `2.163σ` / `2.616σ` | `2.259σ` / `2.837σ` | 13 | `9.252e-03` |
| `QCD_compaction_TS_MJY_th_p5` (`+5%` threshold) | `1.364σ` / `1.876σ` | `1.350σ` / `2.040σ` | 137 | `1.522e-02` |
| **`QCD_peaks_theory_MJY` (BBKS peak theory)** | `2.341σ` / `2.981σ` | **`2.562σ` / `3.163σ`** | **0** | **`0`** |
| `Legacy_Gaussian_PS_RD` (naive `solve.cpp`-like) | `0.000σ` / `0.723σ` | `0.000σ` / `0.565σ` | 312 | `1.522e-02` |

**Key physical conclusions (within the stated partial-result scope):**
1. **No `1σ` compatible region exists** in any physically consistent compaction model; even **`f_PBH = 1` dark matter** is excluded by microlensing + LVK across the entire PTA mass range (`f_PBH,max <= 1.52e-2` everywhere in `3σ`!).
2. **Naive Gaussian-window linear Press–Schechter** (`Legacy_Gaussian_PS_RD`) **understates the tension by `1.5–2.6σ`** (`0.000σ` for $f\le 1$ and `0.565–0.723σ` for `obs`, vs. `1.70–2.56σ` and `2.21–3.16σ` in the fiducial compaction/peaks models), explaining why uncalibrated analyses appear spuriously compatible.
3. **Where a marginal `2–3σ` region survives under threshold statistics** (`QCD_compaction_TS_MJY`), it concentrates at the **LIGO–OGLE crossover gap**: $\Delta \approx 0.1$–$0.2$, $\log_{10}(f_*/\mathrm{Hz}) \approx -7.8$ ($f_* \approx 15.8$ nHz), $\langle M_{\mathrm{PBH}} \rangle \approx 0.7$–$1.0\,M_\odot$, $\log_{10} A_\zeta \approx -1.85$, with allowed dark-matter fraction **$f_{\mathrm{PBH}} \lesssim 8.4\times 10^{-3}$** at best fit (`<= 1.43e-2` across all `3σ` points). Across $\Delta \in [0.2, 1.5]$, tension stays in `2.47–2.86σ` (`f_max` in `3.4e-3` to `1.28e-2`).
4. **Switching from threshold statistics to BBKS peak theory pushes the entire Gaussian log-normal parameter space past `3σ`** (`3.163σ`, `0` surviving grid cells at `3σ`). Thus, **the survival of a `2–3σ` sub-percent PBH window is directly sensitive to the unresolved peak-theory vs. threshold-statistics ambiguity** — quantitatively confirming why `PC-003182` remains partially resolved!
5. **Non-Gaussianity sensitivity at $\Delta = 0.4$ (QCD kernel, `f_PBH <= 1`, true $\log_{10} A \le u$ max):** Gaussian (`3.090σ`, interior best $\log_{10} A = -1.7600$ at $f_* = 10^{-8}$ Hz, vs. `3.543σ` boundary-only pre-revision); quasi-inflection-point $\beta = 3$ (`3.671σ`, `-1.8595`); curvaton $r_{\mathrm{dec}} = 0.9$ (`2.107σ`, `-1.4067`); quadratic $f_{\mathrm{NL}} = -1$ (`1.902σ`, `-1.3939`); quadratic $f_{\mathrm{NL}} = -2$ (`1.201σ`, `-1.3499`), qualitatively reproducing `arXiv:2306.17149v3`.

### 5.4 Reproducibility of Certifications and Joint Analysis

Revision 1 bundles all analysis and certification scripts under `scripts/` (`audit_archive.py`, `theorems_cert.py`, `joint_pta_pbh_analysis.py`) together with `data/pbh_mf_grid.json` and exact provenance/checksums in `data/external_sources.json`. Because `gfranciolini/QCD-SIGW` carries `LGPL-3.0` + extra conditions, its two kernel tables (`data/kernels_ng15.npz`, SHA-256 `dd64f5e5...`, git blob `0463e74f...`; `data/flat_spectrum.npz`, SHA-256 `df3fc9d5...`, git blob `b7aaeb94...`) are fetched externally at pinned commit `e9898f1542579b08c5429a12a0007c2fa5d9ca94` and verified by SHA-256 inside `scripts/joint_pta_pbh_analysis.py` before computing `data/joint_analysis.json`.

---

## 6. Verification References

- **Primary sources inspected directly (arXiv LaTeX sources / metadata):**
  1. A. Sesana and D. G. Figueroa, *Nanohertz Gravitational Waves*, Annu. Rev. Astron. Astrophys. (2026), https://arxiv.org/abs/2512.18822 (v2)
  2. G. Franciolini, A. J. Iovino, V. Vaskonen, and H. Veermäe, *The recent gravitational wave observation by pulsar timing arrays and primordial black holes: the importance of non-Gaussianities*, Phys. Rev. Lett. **131**, 201401 (2023), https://arxiv.org/abs/2306.17149 (v3)
  3. D. G. Figueroa, M. Pieroni, A. Ricciardone, and P. Simakachorn, *Cosmological Background Interpretation of Pulsar Timing Array Data*, Phys. Rev. Lett. **132**, 171002 (2024), https://arxiv.org/abs/2307.02399 (v3)
  4. J. Ellis, M. Fairbairn, G. Franciolini, G. Hütsi, A. Iovino, M. Lewicki, M. Raidal, J. Urrutia, V. Vaskonen, and H. Veermäe, *What is the source of the PTA GW signal?*, Phys. Rev. D **109**, 023522 (2024), https://arxiv.org/abs/2308.08546 (v2)
  5. G. Franciolini, X. Pritchard, and Y. Tada, *QCD Crossover Transfer Functions for Scalar-Induced Gravitational Waves in the PTA Band* (2026), https://arxiv.org/abs/2609.29078 (v1); public kernel table `kernels_ng15.npz` & `flat_spectrum.npz` at https://github.com/gfranciolini/QCD-SIGW
  6. B. Carr, A. J. Iovino, G. Perna, V. Vaskonen, and H. Veermäe, *Primordial black holes: constraints, potential evidence and prospects*, Riv. Nuovo Cim. (2026), https://arxiv.org/abs/2601.06024 (v2); MIT-licensed curves at https://github.com/vianvask/PBHconstraints
  7. Z.-C. Zhao, S. Wang, Q.-H. Zhu, and X. Zhang, *Reassessing the SIGW Interpretation of PTA Signal: The Role of Third-Order Gravitational Waves and Implications for the PBH Overproduction*, Phys. Rev. D (2026), https://arxiv.org/abs/2603.05191 (v2)
  8. I. Musco, K. Jedamzik, and S. Young, *Primordial black hole formation during the QCD phase transition: threshold, mass distribution and abundance* (2023), https://arxiv.org/abs/2303.07980 (v2)
  9. A. Karam, N. Koivunen, E. Tomberg, V. Vaskonen, and H. Veermäe, *Anatomy of single-field inflationary models for primordial black holes*, JCAP **03**, 013 (2023), https://arxiv.org/abs/2205.13540
  10. Sz. Borsányi et al., *Calculation of the axion mass based on high-temperature lattice quantum chromodynamics*, Nature **539**, 69 (2016), https://arxiv.org/abs/1606.07494 (Table S2)
  11. The NANOGrav Collaboration, *KDE Representations of the Gravitational Wave Background Free Spectra Present in the NANOGrav 15-Year Dataset*, DOI `10.5281/zenodo.21844115` (CC BY 4.0, 2026-08-07)
