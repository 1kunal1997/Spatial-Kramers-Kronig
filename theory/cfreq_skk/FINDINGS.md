# Idea B feasibility: sKK at complex frequency (2026-10-12)

**Question.** Long, Catrysse, Han & Fan (LSA 15:48, 2026), Theorem 1: under a decaying drive at
ω_c = ω′ − i|ω″|, a passive single-pole Lorentz medium can hit any complex ε(ω_c), including
Im ε < 0. Can we use this to build, from passive materials, sKK profiles that need gain? The
target was King–Horsley–Philbin (PRL 2017) unit-transmission profiles, double or higher poles in
the lower half y-plane. These give R = 0 from the left and t = 1, but ∫Im χ = 0, so they need gain
somewhere.

**Verdict.** It works in the frequency domain and fails in the time domain. The failure is not a
design problem; it follows from causality.

## What was done (all in `theory/cfreq_skk/`)

| file | what |
|---|---|
| `cfreq_lib.py` | s-pol transfer matrix (E, E′/μ) valid at complex ω. Its layer matrix is even in q, so it needs no branch choices. Also: the closed-form Theorem-1 design and exact time-domain synthesis (cos and sin drives combined, so no Hilbert-envelope artefacts). A contour-shifted synthesis extends the usable dynamic range. |
| `sanity_check.py` | Checks: vacuum slab, the Airy formula, the design reproducing its target to 1e-16, passivity on the real axis, and the Lorentzian sKK one-way at real ω (\|t\| matches KHP Eq. 6). |
| `fdtd_check.py` | Independent 1-D FDTD with a Lorentz auxiliary-differential-equation (ADE) update and no Fourier transforms. Reproduces the time-domain verdict. |
| `fig_cfreq_feasibility.py` | Figures B1–B4 (`freq`, `trunc`, `time`, `grow`) → `figures/` |

Units: c = 1, λ_r = 1 (the period T_r = 1), ω_c = 2π(1 − iη). The target profile is a sum of
six random 4th-order poles with a cos² tail window over |y| ≤ 2.5λ_r. Its Im χ reaches −0.73.

## Findings

1. **Frequency domain works (B1).** The realised structure is passive at every real ω (min Im ε
   is 7e-22, i.e. ≥ 0). At ω_c it reproduces the target exactly. At η = 0.05: |r_L|² = 4e-8,
   |r_R|² = 31, |τ − 1| = 2e-3. The gain points are exactly where γ < 2|ω″| (B1d), as in Long's SI
   Eq. S18. The resonators sit within ±3 % of ω_r, with Q ≲ 20 at η = 0.05. At ω_r the same
   structure is an ordinary lossy, weakly asymmetric slab.
2. **Truncation errors are amplified at complex frequency (B2).** Under a decaying drive, an error
   at depth L reaches the front face weighted by about e^{4|k″|L} in power, with |k″| = 2πη/λ_r:
   the incident wave grows going in and the reflected wave grows coming back. With 1/y² tails
   and a sharp cut, η = 0.1 and L = 20λ give |r_L|² ~ 1e8. Higher-order poles (KHP still gives
   t = 1) and a smooth window bring this down to 1e-10–1e-8 at L = 4λ. This is manageable, and it
   is the trade-off a paper would have to state: η·L/λ ≲ 0.1–0.3.
3. **Time domain: virtual gain never settles (B3, FDTD-confirmed).**
   - **Homogeneous 1λ slab.** Targets with Im ε(ω_c) > 0 converge to τ(ω_c) to 1e-7–1e-13. Every
     target with Im ε(ω_c) < 0 diverges relative to the drive, whatever the turn-on (smooth C∞,
     up to 40 periods) and whatever member of Long's one-parameter family is used: zero periods
     within 5 %. FDTD gives 0.036 → 1.17 → 2.06 → 4.7 → 50 → 243 at t = 10 … 60, against Fourier
     synthesis at ~2 at t = 30 and ~250 at t = 60.
   - **Cause.** Im ε(ω_c) < 0 needs γ < 2|ω″|. Each Lorentz term with γ > 2|ω″| has Im > 0 at ω_c,
     so for a sum of Lorentz terms this "needs" is strict. That puts material poles, and an
     accumulation of slab poles (B3b), between the real axis and ω_c. Their free ringing decays
     slower than the drive.
   - **Equivalent picture.** In the frame co-decaying with the drive (fields × e^{|ω″|t}) each
     oscillator's damping becomes γ − 2|ω″| < 0, i.e. it is unstable. The "steady state" is the
     particular solution of an unstable system, and no causal turn-on reaches it.
   - **sKK realisation (B3c).** |r_L|/|E_inc| never approaches the predicted 2e-4. It sits at
     O(1), the same as right incidence. A passive-at-ω_c sKK control (Horsley Lorentzian,
     γ = 1.5·2|ω″|) converges exactly to its predicted |r_L| = 3.2e-3 and |r_R| = 0.43.
   - **Long et al.'s own perfect lens (B3d).** Using their Table 1 media in 1-D at normal
     incidence, the frequency-domain result is t = 0.994, r = 0.004. In the time domain |r| ≥ 0.07
     at all times, and the response diverges at the predicted rate, set by a strip pole at
     Im ω = −0.289ω_r versus ω_c at −0.3185ω_r.
   - **Prior art.** The general condition is known: the drive must decay slower than every mode
     (Lalanne & Wu, arXiv:2508.10742; one sentence in Guan et al., Science 2023; Khurgin et al.
     2026; Xue et al. 2026). Applying it to Long's Im ε < 0 media seems to be unstated. See
     `research/prior_art_virtual_gain_stability.md`.
4. **The stable flip side: growing drive plus lossless media (B4).** With η < 0 (an exponentially
   growing drive) every pole lies below ω_c, so the steady state is always reached. Theorem 1
   then gives only Im ε(ω_c) > 0 targets, but it reaches them with γ → 0, i.e. lossless Lorentz
   media.
   - **Result.** A γ = 1e-4 structure built for a Horsley Lorentzian sKK absorber is stable and
     converges to |r_L| = 9.6e-4 against |r_R| = 0.089, with |τ| = 0.40: one-way reflectionless
     "virtual absorption" with no material loss.
   - **Truncation now helps.** Errors from depth are suppressed, the reverse of finding 2.
   - **Caveats.** At real ω the structure is a forest of narrow resonances. Even with γ → 0 it
     absorbs at real ω by resonance absorption, so "lossless" is subtle there. Its ω0² > 0
     condition limits growth rates to |η| ≲ 0.03 for this profile.

## What this means for idea B

- **The original pitch** (passive realisation of gain-requiring sKK, unit transmission) is not
  physically observable. A unit-transmission sKK needs ∫Im χ = 0, hence virtual gain somewhere,
  hence a pole in the strip, hence no steady state.
- **What survives:**
  - **(a)** An sKK version of coherent virtual absorption: lossless media, growing drive, one
    side, every angle, any sKK profile. This is stable and checked here. The time-reversed
    release and its direction have not been looked at.
  - **(b)** A short paper or comment showing that Long et al.'s Im ε < 0 media (antimatter,
    perfect lens) are dynamically unreachable. The general condition is known, so only the
    application is new; it is also adversarial toward a published paper.

## Not done / caveats

- 1-D only, s-pol / normal incidence (oblique angles not run in the time domain).
- Single-Lorentz-pole media only. A multi-pole "virtual gain" without strip poles is ruled out for
  Lorentz sums (each term with γ > 2|ω″| has Im > 0 at ω_c).
- State preparation (a pre-pulse that loads the exact steady state) would in principle work, but
  any error grows at rate |ω″| − Γ. Not explored.
- B4's release dynamics and direction, the chirped lossless medium (sKK at every growing ω), and
  the Kim–Krasnok–Alù Science review were not checked.

## B+A (Hayran 2021 + complex frequency): `research/hayran_BplusA_assessment.md`

Verdict: drop as its own paper; fold ~3 paragraphs into B. The decaying-envelope trick flips an
oscillator's DAMPING sign, never its oscillator-STRENGTH sign. Hayran's cloak needs strength-sign
gain, because it sits in the Landau–Zener regime. The passive section therefore absorbs again
(amplitude 3.8e-4 against a target of ~1). The complex-k dual penalises exactly the time-reflected
channel. Space-time sKK is already in Horsley & Longhi, PRA 96, 023841 (2017). Checks:
`research/theory/ba_checks.py`.

## Item 5: release after a growing drive, and angles (`exp_release_angle.py` → `data/release_angle.npz`, `fig_release_angle.py` → B5, B6)

**Setup.** The B4 structure: a Horsley Lorentzian target (A = −0.1, δ = 0.15λ, cos² window
|y| ≤ 2λ) built with Theorem 1 at η = −0.02. The pulse: a 10 T_r C∞ turn-on, 60 T_r of
e^{+2π·0.02 t} growth, then a 2 T_r C∞ turn-off. Exact Fourier synthesis over a 16384 T_r window.

1. **Energy is set by the real-frequency spectra (Parseval).** For any finite pulse into a linear,
   time-invariant structure, the total reflected, transmitted and absorbed energies equal the
   |D(ω)|²-weighted averages of the ordinary real-frequency |r|², |t|² and A. Every time-domain
   total matched this to 3 digits. An exponential envelope therefore cannot create or remove net
   absorption; it only moves energy around in time. The "envelope as a loss knob" framing is wrong
   in the energy sense.
2. **Near-lossless and under-resolved (Q = 10⁴, N = 400) is the B4 case.** Reflection during the
   drive is 7e-7 of the pulse energy, as predicted, so the one-way window is real. After the drive
   stops, 46 % of the energy comes back as delayed reflection, peaking about 730 T_r later. A
   further 10 % comes out as delayed transmission, and 31 % is eventually dissipated by the tiny γ.
   Integrated over the pulse, this is a mediocre mirror.
3. **The Theorem-1 design of a Lorentzian sKK is exactly a chirped-resonance medium.**
   - **Analytic.** ω₀²(y) = a² − b² − γb − a(2b + γ)·y/δ is linear in y, ω_p² = a(2b + γ)|A|/δ
     times the window, and γ is uniform. This was verified to 1e-14 (B5d). It is Ye et al. 2017's
     medium.
   - **At any frequency** with Im(ω² + iγω) > 0, the medium's ε(y, ω) is a Lorentzian in y with
     residue A, fixed for every ω, and pole depth δ_ω = δ·Im(ω² + iγω)/(a(2b + γ)).
   - **Consequences.**
     - At every real ω in the resonance band it is a one-way sKK absorber with the same |τ|.
     - The condition Im(ω² + iγω) > 0 at a decaying ω_c is exactly γ > 2|ω″|, the stability
       condition. The "handedness flip" for γ < 2|ω″| therefore lives entirely in the
       unobservable regime.
   - **At real ω the pole depth is δ·γ/(2b + γ)**, i.e. 3.7e-4λ at Q = 10⁴. The absorption is
     resonance absorption; its strength does not depend on γ, but N must resolve that depth.
   - **Numbers (B5c).** For Q = 10⁴: N = 400 gives R_L ≈ 0.47, N = 4000 gives 7e-3, and
     N = 40000 gives 1e-6. Q = 10³ is resolved at N = 4000, and Q = 100 at N = 400. Once
     resolved, the real-frequency band (±10 %) gives R_L ≈ 1e-6 and A ≈ 0.86, the same values as
     the ω_c prediction.
4. **Resolved budgets (B5b).** At Q = 10⁴/N = 4000, Q = 10³/N = 400 and Q = 100/N = 400, the
   pulse is 83–84 % absorbed, 16 % transmitted, and ≤ 0.8 % reflected in total. Absorption
   happens whether or not the drive grows, because the structure is a real-frequency absorber. So
   the growing drive's only effect is to widen the effective pole depth during the pulse,
   δγ/(2b + γ) → δ. That temporarily hides under-resolution, and the energy returns afterwards.
5. **Angles (B6).** At ω_c the realised structure reproduces the ideal target at every angle, s
   and p. Time-domain checks at 45° (s and p) and 70° (s) settle onto the prediction during the
   drive. |r_L|² ≤ 2e-6 up to 45° (p even lower, 5e-8 near 45°), then rises: 2e-4 at 60°, 3e-3 at
   70°, 5e-2 at 80°, 0.7 at 89°. The resolved real-frequency structure (Q = 100) shows the same
   curve, so the grazing rise is the profile's finite length (smaller k_y = k₀cosθ makes the
   window look abrupt), not the complex frequency. Release budgets at 45°/70° behave like 0°:
   delayed reflection 0.54/0.61 for the under-resolved Q = 10⁴ structure.
6. **Not fully understood (small).** For Q = 10⁴/N = 4000, the 0.7 % delayed reflection is
   emitted very late (t₅₀ ≈ 7400 T_r). The energy totals are Parseval-exact, so this does not
   affect the budget.

**Bottom line for item 5.** The release does undo the "virtual" reflectionlessness in the energy
budget whenever the structure is not already a real-frequency absorber. When it is (resonance
zone resolved), no special envelope is needed: graded low-loss resonators already give a broadband
one-way sKK absorber (Ye 2017's mechanism, recovered here exactly through Theorem 1).

## B7–B9: stable virtual gain from passive two-pole media → one-way invisible sKK (2026-10-12)

Code: `cfreq_lib.py` (new section: `eit_shape`, `eit_design`, `eps_eit`, `eit_poles`,
`fano2_design`, `eps_fano2`, `rt_model`), `exp_stable_gain.py` → `data/stable_gain.npz`,
`fdtd_twopole.py` → `data/fdtd_twopole.npz`, `fig_stable_gain.py` → B7, B8, B9.

**Idea.** B3 fails because a single Lorentz term has Im χ(ω_c) < 0 only if γ < 2|ω″|, i.e. its pole
rings longer than the drive decays. That is a property of single-pole media, not a law. In two-pole
media the decaying drive re-weights the two poles differently, so Im χ(ω_c) < 0 is possible with
every pole decaying faster than the drive.
- **EIT medium.** A lossy bright oscillator (γ₁ = 10|ω″|) carries the polarisation and is
  stiffness-coupled (κ = 6ω_r|ω″|) to a LOSSLESS dark oscillator (γ₂ = 0, detuned −0.2|ω″|).
  It is passive by construction. In the frame co-decaying with the drive the dark mode has gain
  and the bright mode loss; strong coupling shares the loss, so every hybrid mode stays damped.
  Margin = slowest material-pole decay / |ω″| ≥ 2.
- **Two-line medium.** χ = f₁/D₁ − f₂/D₂ at a common ω₀, with γ₁ = 10|ω″| > γ₂ = 4|ω″|.
  Exact real-axis passivity condition: f₂/f₁ ≤ γ₂/γ₁. Hole depth fixed at 0.9 of that limit.
- **Design per layer.** ω₀ sets the phase of χ(ω_c), the oscillator strength sets its size, and
  the smallest-strength root is kept. Every phase of χ(ω_c) is reachable, the design is exact to
  1e-14, and every layer is passive (min Im ε over real ω ≥ 0).
- **Strength needed.** η = 0.05: ω₀ ∈ [0.86, 1.14]ω_r, ω_p² ≤ 20|χ| (≤ 0.2ω_r² for the sKK
  target), bright Q ≈ 2. η = 0.01: ω₀ ∈ [0.97, 1.03]ω_r, ω_p² ≤ 4|χ| (≤ 0.04ω_r²), bright Q ≈ 10.
  Everything scales with |ω″|.
- **Why lossless media can't do it.** Lossless media can never give stable virtual gain, because
  every mode must decay faster than the drive. A growing drive cannot give virtual gain at all:
  it shifts the balance between the two lines the wrong way.

**B7 (before/after): homogeneous 1λ slab, ε(ω_c) = 1 − 0.3i, η = 0.05.** All three media give the
identical τ(ω_c) = 2.41. Ratio |τ(t)|/|τ(ω_c)| at t = 20/40/60/100 T_r:

| Medium | t = 20 | 40 | 60 | 100 |
|---|---|---|---|---|
| Single Lorentz (B3) | 1.17 | 4.7 | 243 | 4e4 |
| EIT | 1.053 | 1.001 | 0.9996 | 1 |
| Two-line | 0.89 | 1.04 | 1.000 | 1 |

FDTD (complex fields, coupled ADEs, λ/400) reproduces all three, including 242.8 at t = 60 for the
single Lorentz. In the complex-ω map the single-Lorentz slab has its material pole (−0.025ω_r) and
slab poles above ω_c. For EIT the slab poles sit at Im ω ≈ −0.07ω_r (1.4|ω″|, below ω_c) and the
material poles at ≤ −0.11ω_r. The structural margin (1.4), not the material margin (2.2), sets the
settling rate.

**B8: layered one-way-invisible sKK (unit-transmission KHP, needs gain at ω_c).**
- **Simple target.** χ = 0.5δ⁴/(y + iδ)⁴, δ = 0.2λ, cos² window, L = 4λ, N = 400 (λ/100).
  - Ideal at η = 0.05: |r_L|² = 1.6e-9, |r_R|² = 2.1, |τ − 1| = 5e-4.
  - A double pole was rejected: its truncated 1/y² tail leaves ∫χ ≈ 2A/Y, giving |τ − 1| = 2–6 %.
- **Random target.** The B1 profile (six 4th-order poles, |χ| ≤ 0.8, L = 5λ, N = 500).
- **Time-domain results** (synthesis with contour at 0.9|ω″|), read at t = 150 T_r (η = 0.05) or
  800 T_r (η = 0.01). Each value matches its prediction to 3 digits:

| Case (EIT and two-line agree) | |r_L| | |r_R| | |τ| |
|---|---|---|---|
| simple, η = 0.05 | 4.04e-5 | 1.45 | 1.0000 |
| simple, η = 0.01 | 1.18e-5 | 0.529 | 1.0000 |
| random, η = 0.05 | 2.09e-4 | 5.58 | 1.0005 |
| random, η = 0.01 | 4.47e-5 | 1.49 | 1.0004 |

- **Single-Lorentz versions diverge in every case.** At η = 0.01 they first plateau, because
  Long's κ-rule gives every non-gain layer γ = 2|ω″| exactly, a pole at the drive's own decay
  rate. Gain layers then take over.
- **FDTD, simple target at η = 0.05.**
  - EIT settles to |r_L| = 3.5e-5 and |τ| = 1.000 by t ≈ 40 T_r.
  - Two-line settles to 2.4e-5 by t ≈ 50 T_r.
  - The offset from 4.0e-5 is FDTD's own discretisation.
  - Single Lorentz reaches 16.5 at t = 60, against 17.2 from synthesis.
- **Checks on the synthesis.**
  - Contour shifts of 0, 0.5, 0.9 and 0.99|ω″| all agree wherever each is resolved, so no
    structural pole lies in the strip.
  - The late-time blow-ups seen with small shifts are the double-precision floor: they hit
    r_L, r_R and τ at the same moment and move with the shift.
- **Complex-ω map of r_R.** The single-Lorentz structure has a ring of poles around ω_c (−0.025 to
  −0.075ω_r). The EIT structure has none above −0.10ω_r.

**B9: angles (EIT realisation, simple target, η = 0.05).**
- The realised structure equals the ideal staircase at ω_c for every θ, s and p.
- |r_L|² ≤ 4e-6 out to 85° (s) and ≤ 3e-6 (p).
- |r_R|² is O(1) up to about 60° (s). For p it has a Brewster-like dip, 1e-5 at 45°.
- Time-domain checks at 45° s, 45° p and 70° s settle to the predictions (e.g. 70° s:
  |r_L| = 5.72e-4 and |r_R| = 0.398, both predicted and observed).

**Costs and caveats.**
1. **Passive, not lossless.** The dark resonators are lossless; the bright ones must be lossy
   (Q ≈ 1/(10η)). At real ω the structure is an ordinary lossy, passive slab (B8b, ε″ ≤ 0.21).
2. **Dynamic range.** Reaching the |r_L| floor takes about 12–13 e-folds of drive decay at both
   η (t ≈ 40 T_r at η = 0.05, ≈ 200 T_r at η = 0.01). The number of e-folds is set by the
   structural margin, not by η. One-way contrast |r_R/r_L| ~ 1e2–1e3 appears after about 6–8
   e-folds. Synthetic complex-frequency measurement (Kim–Alù; Guan et al.) is the practical
   route. It needs the response analytic between the real axis and ω_c, which these designs
   now satisfy and Long-type designs do not.
3. **Floor and settling.** |r_L| is limited by the frequency-domain truncation floor (window plus
   e^{4|k″|L}, B2), not by the time domain. Settling time scales as 1/η.
4. **Prior art.** Not checked, at Kunal's call (the sKK literature is thin).

## Conventions (checked 2026-10-14, at the advisor's request)

- **Time convention: e^{−iωt}, the same as Long et al.**
  - Long's main text says "Using the e^{−iωt} time convention", just before Eq. 2.
  - The PDF text extraction drops the minus glyph. Eq. 6 confirms it: 1 + ω_p²/(ω₀² − ω² − iωγ) is passive only under e^{−iωt}.
- **The drive decays.** With ω = ω′ + iω″, e^{−iωt} = e^{−iω′t}·e^{ω″t}, which decays iff ω″ = Im ω < 0.
  - Ours: ω_c = 2π(1 − iη), so η > 0 is a decaying drive and η < 0 a growing one.
  - Long's Theorem 1 assumes ω″ < 0. Their numerics state "temporally decaying wave… Im[ω_c] < 0", and SI §VI (after Eq. S18) says ω″ < 0 "corresponds to a temporally decaying wave".
- **Li 2020 and the Kim–Krasnok–Alù review use e^{+iωt}.** There a decaying wave has Im ω > 0. Flip signs when comparing.

## Long et al.'s printed Theorem-1 equations have a sign error (2026-10-13)

- **Where.** Eqs. (11), (13), (16), repeated in the SI, have the wrong sign on every (C − 1) term.
- **Effect.** Plugging the printed solution into Eq. (6) gives ε(ω_c) = 2 − C + iD instead of C + iD. The existence proof is unaffected.
- **Corrected forms**, with c ≡ C − 1, verified numerically:
  - M = [c, −1, ω″c + ω′D; D, 0, ω″D − ω′c]
  - **b** = [c(ω′² − ω″²) − 2ω′ω″D; D(ω′² − ω″²) + 2ω′ω″c]
  - x_p = [ω′² + ω″², 0, −2ω″]
  - x_n = [ω′c − ω″D, ω′(c² + D²), D]
  - x = [ω₀², ω_p², γ] = x_p + α x_n.
- **Relation to `lorentz_design`.** It is this family with α = κ = ½κ_max, shared by all layers, where κ_max = 2|ω″|/max(−Im χ) keeps every γ > 0.
  - x_p alone is a degenerate anchor: zero strength, and 0/0 at ω_c.

## B1s: single-Lorentz (Long-type) realisation of the SIMPLE unit-transmission target (`fig_cfreq_feasibility.py freq_simple`)

This was the frequency-domain-only figure for advisor update #1.

**Target.** The KHP 4th-order pole χ(y) = 0.5δ⁴/(y + iδ)⁴·W(y).
- δ = 0.2λ_r is a length.
- W is a cos² window: 1 for |y| ≤ 1, falling to 0 at |y| = 2.
- 400 layers of λ/100.
- Im χ is odd, reaching ±0.389.
- ∫χ ≈ −1.6e-4, so |τ| ≈ 1.
- Why 4th order: KHP PRL 118, 163201, p. 2, after Eq. 6, says that poles of order ≥ 2 give zero reflection and perfect transmission. A truncated double pole leaves |τ − 1| ≈ 2–6 % (its 1/y² tail gives ∫χ ≈ 2A/Y); 4th order gives 5e-4.

**Panels.**
- **a:** the target at ω_c, with gain shaded.
- **b:** the same layers at real ω_r: passive and lossy.
- **c:** the η sweep, 0.005–0.12, redesigned at each η.
- **d:** γ/2|ω″|, ω₀/ω_r and 10ω_p/ω_r per layer.

**Numbers.**
- Min Im ε over real ω is 1e-21, i.e. ≥ 0.
- At real ω_r: |r_L|² = 0.0125, |r_R|² = 0.0084, |τ|² = 0.695.
- At η = 0.05 (ω_c): |r_L|² = 1.6e-9, |r_R|² = 2.1, |τ − 1| = 5.0e-4.
- Centre layer: γ/2|ω″| ≈ 1, ω_p ≈ 0.18ω_r, ω₀ ≈ 1.03ω_r.

## B1z: the η → 0 limit is SINGULAR, not smooth (`fig_cfreq_feasibility.py eta_zero`)

**Question (advisor).** As η → 0, ω_c → ω_r and |τ(ω_c)| stays 1. Must there then be real gain at real frequencies?

**Answer.** Only at η = 0 exactly. For every η > 0 the redesigned structure is passive at every real ω, and the η → 0 limit is discontinuous.
- **a, b.** ε(y, ω_r) is the same for η = 0.05, 0.01 and 0.002.
  - It converges to the fixed passive profile χ_r = |χ|²/(χ* − 2iM), with M = max(−Im χ), so Im χ_r ≥ 0.
  - The target's gain dip at y ≈ −0.1 becomes the biggest loss peak.
- **c, d.** Each layer's Lorentz line narrows in proportion to η, and never goes negative at any real ω.
  - Plotted against (ω − ω_r)/|ω″|, all η collapse onto one curve.
- **Why it is singular.**
  - **The scalings.**
    - κ = ½κ_max ∝ |ω″|, so ω_p² = ω_r κ|χ|² ∝ η.
    - γ = 2|ω″| + κ Im χ ∝ η.
    - ω₀² − ω_r² ∝ η.
  - **Consequence.**
    - The distance from ω_r to ω_c is |ω″| ∝ η.
    - The linewidth is also ∝ η.
    - So ε still changes by O(1) between ω_r and ω_c however small η is.
    - Continuity (ε(ω_c) → ε(ω_r)) would hold for one fixed material, but each η has its own material.
- **At η = 0** the family degenerates to γ = 0 and ω_p = 0, i.e. vacuum. Long's window 0 < γ < 2|ω″| closes, and only real gain remains.
- **e.** |τ(ω)|² over real ω is 1 except in a lossy dip of width ~η at ω_r, with |τ|² ≈ 0.69 at every η.
  - Away from ω_r it is 1 only because the medium vanishes (ω_p → 0).
- **f.** As η runs from 1e-4 to 0.1:
  - |τ(ω_c) − 1| = 5e-4 is flat (the truncation floor).
  - 1 − |τ(ω_r)|² ≈ 0.31 is flat.
  - γ_max ∝ η and ω_p,max ∝ √η.
- **Caveat.** Small η needs Q ~ 1/η, and single-Lorentz virtual gain never settles in time (B3). So η → 0 is a limit of the frequency-domain design, not an operating regime.

## B3a confirmed in COMSOL (2026-11-12)
COMSOL 6.4's built-in "Electromagnetic Waves, Transient" interface (`ewt`) with its built-in
Drude–Lorentz polarization reproduces B3a for the two solid curves. Model and scripts are in
`comsol/` (see the README there). Result:
- Gain slab (γ/2|ω″| = 0.5): B3a quantity 243 at t = 60 T_r, same as TMM × FFT.
- Lossy slab (1.5): 1.000.
- The complex exit field converges to TMM × FFT at second order in the time step. Median
  difference: 3.7e‑2 / 9.3e‑3 / 2.3e‑3 (gain slab) and 8.8e‑3 / 2.2e‑3 / 5.4e‑4 (lossy slab)
  at T_r/100, /200, /400.
- Figure: `figures/B3a_comsol_check.png`.

The `temw` / `teew` / `ewfd` choice: `teew` (Time Explicit) has no dispersive materials. `ewfd`
and `emw` are frequency domain. `ewt` takes any number of Drude–Lorentz terms, including a
negative oscillator strength (checked), so it also covers the two-line medium of B7.

## TO REVISIT (Kunal): why every pole must decay faster than the drive (2026-11-13)
Reminder: come back to this and understand it quantitatively. It is why Long-type single-Lorentz
media fail.

**Derivation.**
1. Linear response, e^{−iωt} convention: y(t) = (1/2π) ∫ H(ω) X(ω) e^{−iωt} dω. Here H is
   t(ω) or r(ω) of the structure and X is the drive spectrum. TMM × FFT computes exactly this.
2. For t > 0, e^{−iωt} → 0 in the lower half ω-plane, so the contour can be closed there. The
   residue theorem turns y(t) into a sum over the poles in the lower half-plane: a pole at ω_n
   contributes (residue) × e^{−iω_n t}.
3. A switched-on drive e^{−iω_c t} has X(ω) ∝ 1/(ω − ω_c). That pole gives H(ω_c) e^{−iω_c t},
   the frequency-domain answer. Each pole ω_n of H gives c_n e^{−iω_n t}
   = c_n e^{−i(Re ω_n)t} e^{−|Im ω_n| t}, a free oscillation. The turn-on shape changes the
   amplitudes c_n only, never the exponents.
4. Dividing by the drive:
   y/x = H(ω_c) + Σ c_n e^{−(|Im ω_n| − |ω″|)t} e^{−i(Re ω_n − ω′)t}.
   This settles to H(ω_c) iff |Im ω_n| > |ω″| for every pole n of the structure.
5. Same statement from the ODE: D(ω_n) = 0 is exactly the condition for the undriven
   P̈ + γṖ + ω₀²P = 0 to have the solution e^{−iω_n t}. A pole is a frequency at which the
   system oscillates with no input.
6. Single Lorentz: the pole is at −iγ/2 and Im ε(ω_c) ∝ (γ − 2|ω″|). Gain at ω_c therefore puts
   the pole above the drive, so it diverges.

## Material poles are necessary, not sufficient: thick virtual-gain slabs "lase" (2026-11-13)
- **Material poles** are the poles of ε(ω), a bulk property: −iγ/2 for a single Lorentz;
  −0.10 and −0.25 (two-line) or −0.110 and −0.140 (EIT), in units of ω_r.
- **Slab poles** are the poles of t(ω) of the finite structure, i.e. the bright dots in the
  B7 maps. They are Fabry–Pérot modes and they set the time domain. They pile up against each
  material pole: there |ε| → ∞, so n·L/λ → ∞ and the FP orders m = 0, 1, 2, … run off to
  infinity there. Checked for the 1λ EIT slab (2026-11-14): the chain of bright dots ending at the
  material pole 1.0651 − 0.1098i has m = 0, 1, …, 9 exactly, with |ε| = 0.26 → 17.6 along it.
  The material pole is an accumulation point of slab poles, which is why a material pole above
  the drive always means failure.
- **How to read the maps.** Bright dots are slab poles, the only things that ring. × marks a
  material pole: it is not a pole of t and not a mode of the slab. Near it the faces become
  near-perfect mirrors (|ε| huge), so the background is dark (t ≈ 0), and that high-finesse
  cavity has dense, sharp resonances (the bright chain). Dark regions are just |t| < 1, not modes.
  The sKK figure of merit (τ(ω_c) = 1, r_L(ω_c) = 0) is the value at the ★ only; a |t| = 1
  contour elsewhere in the plane means nothing.
- **Criterion.** "Every pole of the structure (t and r share them) strictly below the drive
  line" is necessary AND sufficient for settling. The material-pole condition is the part of it
  that does not depend on L.
- **Highest slab pole vs thickness** for a homogeneous slab with ε(ω_c) = 1 − 0.3i,
  η = 0.05, drive at −0.05:

| medium | L = 1λ | 2λ | 3λ | 4λ | 6λ |
|---|---|---|---|---|---|
| two-line | −0.061 | **−0.050** | −0.044 | −0.040 | −0.035 |
| EIT | −0.070 | −0.052 | −0.042 | −0.036 | −0.028 |
| single Lorentz | −0.026 | −0.025 | −0.025 | −0.025 | −0.025 |

- Above about 2λ the two-pole slabs have a Fabry–Pérot pole above the drive. In the frame
  that decays with the drive, the slab is a gain medium (ε″(ω_c) < 0) between two weak mirrors.
  Once the round-trip gain beats the mirror loss, it lases. Threshold estimate (corrected
  2026-11-14): a pole sits on the drive line when |r′(ω_c)|² |e^{2i n(ω_c) ω_c L/c}| = 1, with
  the ABSOLUTE spatial growth Im(n ω_c) = −1.25 per λ, not the |τ| = 2.41 relative to vacuum.
  With |r′|² = 0.0054 this gives L_th = ln(1/|r′|²)/(2·1.25) = 2.09λ, consistent with the table.
  An earlier estimate of "near 3λ" used |τ| and was wrong.
- **1λ vs 5λ, time domain (exp_slab_poles.py → B7_{eit,fano2}_thick.png):**
  - At 5λ, EIT has 6 slab poles above the drive (highest 1.0074 − 0.0313i) and two-line has 5
    (0.9941 − 0.0369i), by the argument principle.
  - |t/t_free| grows to 1.0e5 (EIT) and 4.1e3 (two-line) by t = 100 T_r.
  - The frequency-domain value τ(ω_c) = 0.074 is never reached: above threshold r′²e^{2iφ}
    dominates the FP denominator and τ(ω_c) is a meaningless analytic continuation.
  - Numerics: near a material pole at 5λ the TMM product loses precision (bright "blobs" where
    |t| ~ 1e-8). exp_slab_poles.py uses the closed form t = (1−r′²)e^{iφ}/(1−r′²e^{2iφ}), written
    so no exponential grows; it is checked against 50-digit mpmath.
- **FP order (1λ):** m = 0, 1, 2, … along each chain, integers to 1e-3 (B7 panel d labels m = 1).
  - EIT: m = 1 at 0.9749 − 0.0713i.
  - Two-line: m = 1 at 0.9857 − 0.0605i, the highest pole, spiralling into the pole at 1.002 − 0.100i.
  - The absolute index carries the face-reflection phase convention (principal log); the +1 step
    per dot is what matters.
- |ε(ω)| maps next to |t(ω)|: B7_{eit,fano2}_eps_map.png. Bright = material poles (×),
  dark = zeros of ε.
- Implication: stability is a structure property. Check the poles of t and r for the actual
  structure; the material alone isn't enough. B8 (sKK, about 4–5λ) settles in the time domain.
  **Pole check (2026-11-14):** for the B8 4λ stack (simple target, η = 0.05) the
  argument principle finds 0 poles above the drive over Re ω = 0.05–4 ω_r, for both EIT and
  two-line. The highest poles are −0.1036 (EIT) and −0.0969 (two-line). These sit right at the
  highest material poles (−0.104 and −0.100), so no Fabry–Pérot "lasing" pole approaches the
  drive. This is consistent with weak, local gain (about 0.2λ wide, ε″ ≥ −0.4) and a one-sided
  reflectionless stack with little feedback. B8 panel d (|r_R| map) shows the same.
  Single Lorentz in B8: highest pole −0.028, above the drive, as expected.
- Time-domain verified for 1λ vs 5λ (above); 2–3λ not run in the time domain.

## TO REVISIT (Kunal): why ω₀ ≠ ω_r exactly in the two-line design (2026-11-14)
Reminder: be ready to answer "why is the oscillator resonance not at the drive frequency?"
- ω_r = Re ω_c is the drive carrier (fixed, unit of frequency). ω₀ is a material parameter chosen
  by the design so that ε(ω_c) hits the target exactly, including ε′(ω_c) = 1, i.e. Re χ(ω_c) = 0.
- One Lorentz term at the complex frequency ω_c = a − ib:
  D(ω_c) = (ω₀² − a² + b² − γb) + i·a(2b − γ), so Re χ(ω_c) = 0 needs ω₀² = a² − b² + γb.
  B3 (γ = b, ratio 0.5) gives ω₀ = a exactly.
- Two lines sharing one ω₀ (fano2: γ₁ = 10b, γ₂ = 4b): the real parts Xₙ = ω₀² − a² + b² − γₙb
  can't both vanish, so the weighted sum must: (f₁/|D₁|²)X₁ − (f₂/|D₂|²)X₂ = 0.
  With f₂/f₁ = 0.36, |D₁| ≈ 8ab and |D₂| ≈ 2ab, this gives ω₀² = a² + 1.74b², so
  ω₀ = 1.0022a at η = 0.05. (At f₂/f₁ = 0.40, since 2026-12-11: ω₀² = a² + 1.89b², ω₀ = 1.0024a.)
- It is an O(η²) correction (it vanishes as b → 0), not a detuning knob.
- EIT and the sKK stacks: each layer's ω₀ is solved in the same way to hit that layer's χ(ω_c), so the ω₀
  spread across layers (B8 EIT: 0.86–1.14 a) is the design, not a mistake.

## TO REVISIT (Kunal): branch cuts / ω₀ jumps in the two-line Lorentz parameters (2026-12-11)
Reminder: understand why the per-layer ω₀(y) of the two-line sKK stack jumps (B8b, advisor item i).
Start from "Lens replication + two-line ω₀ jumps" below: with γ₁, γ₂ fixed and one shared ω₀, the
phase of χ(ω_c) a layer can reach winds only ≈1.4 turns as ω₀ sweeps, while the target's arg χ(y)
winds ≈1.87 turns across the profile, so ω₀(y) must hop to another solution at least once.

## TO REVISIT (Kunal): the two-line medium vs EIT (2026-12-11)
**RESOLVED 2026-12-11:** design switched to the limit f₂/f₁ = 0.40 ("Pre-draft runs" item 0).
Reminder: the two-line χ = f₁/D₁ − f₂/D₂ is the partial-fraction form of two coupled oscillators.
At the passivity limit f₂/f₁ = γ₂/γ₁ it is exactly classical EIT (lossy bright oscillator coupled to a
lossless dark one; "External review triage" item 1). Our design sits at 0.9 of that limit, which is
not standard EIT. Decide whether to design at the limit (literally EIT, easy to defend to a referee).
Reading: Alzar, Martinez, Nussenzveig, Am. J. Phys. 70, 37 (2002), classical EIT with two masses
and springs (short).

## Slowest slab mode vs thickness: analytic law (2026-11-14; `exp_slab_poles.py` → B7_pole_vs_thickness.png)
Homogeneous slab in vacuum, ε(ω_c) = 1 − 0.3i, η = 0.05. Here k(ω) = n(ω)ω/c and r(ω) = (n − 1)/(n + 1).
1. **Exact pole condition:** r(ω)² e^{2ik(ω)L} = 1.
   - Modulus part: **L·Im k(ω) = ln|r(ω)|**. Every pole lies on this curve.
   - Phase part: Re k·L + arg r = mπ. It picks discrete points on the curve, one per FP order m.
2. **Envelope.** The top of the modulus curve tracks the exact highest pole to within 0.0005 ω_r
   for L ≥ 0.5λ. Below that, discreteness matters: only a few poles exist.
3. **First-order closed form** (expanding about ω_c):
   - Im ω_top(L) ≈ −|ω″| + v_g [g − ln(1/|r|)/L], with g = −Im k(ω_c), v_g = 1/Re k′(ω_c), r = r(ω_c).
   - Equivalently, the slowest-mode decay rate is κ(L) ≈ v_g[α + ln(1/|r|)/L], evaluated on the real
     axis. This is the textbook cavity photon decay rate (absorption + mirror leakage).
   - Settling ⇔ κ(L) > |ω″|.
   - **Threshold L_th = ln(1/|r(ω_c)|)/g = 2.09λ.** It is the SAME for EIT and two-line, because it
     depends only on ε(ω_c); dispersion only sets v_g (0.17c EIT, 0.11c two-line), i.e. the slope.
   - Exact first crossing: 2.125λ (EIT) and 2.25λ (two-line), on a 0.125λ grid.
4. **Limits.**
   - L → 0: the top pole goes down to the highest material pole (the FP chain's accumulation point).
   - L → ∞: the top pole tends to the top of the curve Im k(ω) = 0. That is 0.000 for EIT, because
     ε″(ω_r) = 0 (a transparency window gives arbitrarily long-lived modes), and −0.010 for two-line.
5. **Meaning: it is mode lifetime vs drive, not gain per se.**
   - g = −Im(nω_c) = a|n″| + n′|ω″| for n″ < 0. Virtual gain at ω_c therefore always gives g > 0 and
     a finite L_th.
   - Even a gainless nondispersive slab has g = n′|ω″| > 0. For ε = 2, L_th = 3.97λ, exactly
     equal to its pole law Im ω = ln|r|/(nL).
   - Any cavity whose photon lifetime exceeds the drive's decay time fails to settle.
   - Stable for all L requires g ≤ 0, e.g. the B3 lossy slab (ε = 1 + 0.3i).
   - Reflectionless structures (|r| → 0) push L_th → ∞. This is consistent with B8 having no FP
     poles near the drive (heuristic for inhomogeneous stacks: there is no single r there).
6. **Why the material pole is the m → ∞ end** (polariton picture):
   - The slab samples the medium's dispersion k(ω) at k ≈ mπ/L.
   - k(ω) → ∞ only at a pole of ε, i.e. the flat, matter-like end of the polariton branch. So
     ω_m → ω_material as m → ∞.
   - Large-k modes carry almost all their energy in the oscillators. They decay at the oscillator
     rate and don't feel the faces, so they are L-independent.
   - Low-m modes are light-like: they leak through the faces and feel the virtual gain, so they are
     L-dependent and are the ones that cross the drive.
   - One band of modes, two ends.

## External review triage (2026-11-16)
A separate claude.ai session (literature only: no code, plots or numbers) listed concerns. Status of each:

**Already covered:**
- Per-term identity Im ε_j(ω_c) ∝ f_j(γ_j − 2|ω″|): see B3 "Cause" and the B7 notes.
- A sum of positive-strength Lorentzians can't give stable virtual gain: see B3 "Cause".
- Global passivity of the two-line medium:
  - the exact real-axis condition f₂/f₁ ≤ γ₂/γ₁ is used in the design;
  - min Im ε over real ω ≥ 0 is checked numerically for every layer (META min_im_eps_real).
- Turn-on independence: B3 tested smooth C∞ turn-ons up to 40 periods, with no change. Theory says
  the turn-on changes only the residues.
- Long's own geometry in the time domain: B3d (their perfect lens, 1-D, normal incidence)
  diverges; the strip pole is at −0.289 against the drive at −0.3185.
- Prior art for the general "drive slower than every mode" condition: Lalanne & Wu
  arXiv:2508.10742 and Xue et al. 2026 are already cited in B3.
- Dynamic range / SNR: B7–B9 caveat 2 (e-folds needed).
- Synthesized excitation: our TMM × FFT *is* the synthesized protocol (real-frequency response ×
  spectrum of a truncated decaying drive). The ringing problem therefore shows up identically in
  Guan-style experiments.

**Worth adding (new notes or to-dos):**
1. **Negative strength = coupling, not exotic.** A coupled bright + dark oscillator pair (EIT) has
   positive physical strengths, but its χ, written as partial fractions, is broad-minus-narrow.
   So the two-line medium is the partial-fraction form of a coupled-resonator meta-atom. Say this
   in the paper. Sum rule: the net strength f₁ − f₂ = 0.64 f₁ > 0, which is trivially fine.
   **Checked (2026-11-16):** at the passivity limit f₂/f₁ = γ₂/γ₁, the two-line χ is *exactly* (to
   1e-16) a standard EIT medium:
   - a lossless dark oscillator at ω₀;
   - a bright oscillator at ω_b² = ω₀² + γ₁γ₂ with damping γ₁ + γ₂ and strength f₁ − f₂;
   - coupling κ² = ω₀²γ₁γ₂.
   The design value (0.9 of the limit) is not a standard EIT pair: matching the polynomials forces
   κ = 0 unless the dark damping is 0. It should be realizable by a more general passive coupled
   pair (e.g. both oscillators driven), but that is not yet checked. The physical requirement is
   passivity (ε″ ≥ 0 at all real ω), which holds. The minus sign is a partial-fraction artefact,
   not a negative-strength material.
   **The B7 EIT medium is NOT in the two-line family.** Equivalence needs γ_b = γ₁ + γ₂,
   κ² = ω₀²γ₁γ₂ and ω_b² − ω_d² = γ₁γ₂. B7's EIT has γ_b = 10b and κ = 6ab, so γ₁ + γ₂ = 10b and
   γ₁γ₂ = 36b², which has no real roots (100 < 144). Its detuning (ω_b² − ω_d² ≈ 8b²) also
   doesn't match. So the B7 EIT and two-line curves are genuinely different media: they share
   only ε(ω_c), hence the same settled |τ| but different transients.
2. **Scope of the single-pole identity.** It holds for underdamped Lorentz terms only.
   - An overdamped term's slow pole −i(γ/2 − √(γ²/4 − ω₀²)) can sit above the line even when
     γ > 2|ω″|.
   - A Drude term has a pole at ω = 0, always above any decaying-drive line. Strictly, Drude
     media (Guan's superlens) never settle asymptotically, although that pole may be weakly
     excited by a narrowband drive. TO CHECK: residue size and window length for a Drude slab.
   - Our two-line designs are underdamped: γ₁/2 = 0.25 ω_r < ω₀.
3. **Finite observation window.** When a pole sits above the line with a small residue, the
   output tracks the ω_c value for a while before the ringing takes over. Long-type media at
   η = 0.01 show exactly this plateau (B8 notes). Write the window bound
   t_obs ≈ ln(A_ss/A_tr)/(|ω″| − |Im ω_n|) and state which regime each result is in.
4. **Novelty of the thickness law is modest.** Xue et al. (Nat. Commun. 17, 3359, 2026) report a
   "threshold-like point" where virtual gain balances total loss in a WGM microcavity. That is the
   lumped version of our L_th. Frame L_th as its distributed / Fabry–Pérot form, with the new parts
   being: material poles as FP-chain endpoints, and reflectionless sKK pushing L_th → ∞.
5. **Lalanne & Wu framing.** They argue that complex-frequency "loss compensation" is really an
   artificial amplifying medium. Our claims are about the settled response at ω_c, not
   real-frequency loss removal; say so explicitly.
6. **Optional:** a 2λ map (right at threshold) next to 1λ and 5λ; a general theorem for which
   multi-pole passive χ allow Im χ(ω_c) < 0 with all poles below the line (our two-line window is
   one case).

**Not needed now:**
- The μ side: our structures are non-magnetic. It only matters for Long's lens/superscatterer,
  which uses μ.
- Window/periodicity artifacts of Guan-style synthesis: a property of the experiment, not the
  physics.

**To read** (only 2508.10742 and Xue 2026 verified to exist so far):
- Lalanne & Wu, arXiv:2508.10742, full text and supplement;
- Xue et al., Nat. Commun. 17, 3359 (2026);
- arXiv 2506.03485, 2604.26628, 2605.12842, 2609.29293 (unverified);
- Baranov–Krasnok–Alù, Optica 2017;
- Kim et al., PRL 129, 203601 (2022).

## Lens replication + two-line ω₀ jumps (2026-11-16)
- **B3L now uses semi-infinite Medium 1 on both sides** (was vacuum). Evidence that Long et al. use
  Medium 1 as the surrounding/reference medium: their Fig. 2e propagating/evanescent boundaries sit at
  ±0.46 k₀ = Re n₁(ω_r)·ω_r/c, Medium 1's light line (vacuum's would be ±0.185 k₀).
  **Caveat (2026-11-17):** that light line would describe the Medium-1 layers whatever is outside, so it is
  weak evidence. The paper never states the outside medium. Supporting hints: the source sits at z = 0 in
  Medium 1, the image at z = 2λ₀; k₀ is "the wavevector in Medium 1"; SI §VIII's bandwidth study tracks only
  k₀ (Medium 1) and k₁ (Medium 2), with no vacuum wavevector. It doesn't matter for the conclusion: both
  claddings diverge almost identically (below). B3L now plots |t(t)|², |r(t)|² (same-instant ratio, no L/c
  shift; target t = 1). Fig. 2c itself came from a scattering-matrix code (their ref. 62); their bandwidth
  study (S7) varies only Re ω at fixed Im ω, so it never leaves the drive line and cannot see the poles above
  it. With exactly
  complementary media the stack's transfer matrix is the identity, so t = 1, r = 0 for ANY cladding
  and any k∥ (checked, 50-digit mpmath). Numbers with Medium 1 outside: T(ω_c) = 0.988, R = 1.0e-9;
  time domain at t = 40: T = 8.3e4, R = 1.0e4 (diverges as before; vacuum gave 8.0e4 / 1.5e4).
  Medium 1's poles/zeros are branch points of t; the map continues κ = ω√(ε₁/μ₁) down each column,
  so the cuts hang vertically below them (all below the drive line).
- **Table 1 rounding.** Their Lorentz parameters reproduce their ω_r values, but at ω_c
  ε₂/(−ε₁) = 1.0001 and μ₂/(−μ₁) = 0.994. Fine at k∥ = 0 (|t| = 0.994) but evanescent k∥ amplify it:
  |t| = 0.40 at 1.5k₀, 6e-4 at 2k₀. Their Fig. 2c (|t| = 1 to 5k₀) must use the exact ω_c values.
- **Their Fig. 2e is not reproduced.** At ω_r, k∥ = 0 we get t = −0.021 − 0.018i (|t| = 0.028, for
  either cladding), consistent with bulk absorption e^{−Im(n₁)ω_r λ₀/c}·e^{−Im(n₂)ω_r λ₀/c} = 0.18 × 0.16;
  their plot peaks at |t| ≈ 0.58. Unexplained (maybe an unstated normalisation). Keep 2e off the slide.
- **Two-line ω₀ jumps are unavoidable** for this target. With γ₁, γ₂ fixed and a common ω₀, the phase
  of G(ω₀) = 1/D₁ − ρ/D₂ at ω_c is monotonic in ω₀ and spans only 1.41 turns over ω₀ ∈ (0, ∞)
  (1.28 turns on the 0.6–1.4 ω_r design window). The target's arg χ(y) winds 1.87 turns over all non-zero
  layers, |y| ≤ 1.94 (1.77 if layers below 1e-3 max|χ| are dropped; 2 for an infinite profile: a 4th-order
  pole gives 4 × the half-turn of y + iδ). A continuous ω₀(y) would need span ≥ 1.87 turns, so at least one
  jump is forced (least-f₁ choice gives two). Single Lorentz has no jumps because
  γ is a second knob: D = (ω₀² − a² + b² − γb) + i·a(2b − γ) can circle the origin continuously, but only
  by passing γ < 2b, i.e. the gain that makes it diverge.
- **Two-line gain window (on resonance, a ≫ b).** Im χ(ω_c) ∝ (γ₁ − 2b)⁻¹ − ρ(γ₂ − 2b)⁻¹ with ρ = f₂/f₁;
  gain needs ρ > (γ₂ − 2b)/(γ₁ − 2b), passivity needs ρ ≤ γ₂/γ₁; compatible iff γ₁ > γ₂. For γ₁ = 10b,
  γ₂ = 4b: 0.25 < ρ ≤ 0.40; design used 0.36 until 2026-12-11, now 0.40 (the passivity limit = classical
  EIT; "Pre-draft runs" item 0) (checked: ρ = 0.25 lossy, 0.30 gain).
  **Refined (2026-11-17), full derivation in notes/two_line_conditions.pdf:** passivity is exactly
  ρ ≤ min(γ₁/γ₂, γ₂/γ₁), independent of ω₀. For general detuning Δ = ω₀² − ω_r², gain needs
  ρ > ρ_gain(Δ) = (B₁/B₂)(A₂² + B₂²)/(A₁² + B₁²), with A_i = Δ − b(γ_i − b) and B_i = ω_r(γ_i − 2b). For γ₁ > γ₂
  this is smallest on resonance (exact minimum 0.2496 at ω₀ = 1.003ω_r). For γ₁ < γ₂ a window also exists,
  (γ₁ − 2b)/(γ₂ − 2b) < ρ ≤ γ₁/γ₂, but only far off resonance where χ is nearly real: max −Im χ/|χ| = 0.05
  for γ₁ = 4b, γ₂ = 10b, ρ = 0.38. Pure-gain phases are unreachable there, so "γ₁ > γ₂" is a practical
  requirement, not a strict one. One-line summary: at ω_c every line looks as if its width were γ − 2b.

## Lens at fixed k∥ ≠ 0: the background itself does not settle (2026-11-17, preliminary)
- B3L2_lens_kpar.png (fig_lens_kx, backup, NOT for the talk): TM, Medium 1 outside, Medium 2 refit so
  ε₂(ω_c) = −ε₁(ω_c), μ₂(ω_c) = −μ₁(ω_c) exactly (γ kept; ω_p, ω₀ change < 0.2 %), so |t(ω_c)|² = 1 at all k∥.
- At fixed real k∥ ≠ 0, Medium 1's light-line branch points (ω²ε₁μ₁ = k∥², i.e. its grazing waves) sit ABOVE
  the drive line: Im ω = −0.012, −0.096, −0.199, −0.291 ω_r at k∥/k₀ = 0.1, 0.3, 0.5, 0.8; at k∥ = k₀ one sits
  exactly on ω_c; for k∥ > k₀ a high-frequency one (6.3 − 0.24i at k₀, 11.3 − 0.07i at 2k₀).
- So Medium 1 ALONE (no lens, same planes) diverges too: |t(10 T_r)|² = 5.7e6 (0.1k₀), 4.0e4 (0.3k₀), 71 (0.5k₀),
  vs the lens 3.9e6, 8.5e3, 4.7. Every point is checked on two contours (c, 0.75c), and they agree.
  At k∥ = 0 Medium 1 alone settles (0.86 at t = 10, → 1) while the lens diverges: normal incidence is the clean test.
- Not reached: k∥ ≥ 0.8k₀ (the two contours disagree) and evanescent k∥ (|t| ~ e^{2κλ₀} at real ω, beyond double precision).
- Physics: a source with fixed spatial profile (Long's Gaussian) has fixed real k∥; in any background, waves near
  grazing at that k∥ decay slower than the drive (in vacuum the branch point ω = k∥ is ON the real axis). Fixed-angle
  excitation (B9, k∥ = ω sin θ) has no such branch point, which is why B9 settled. TO CHECK before any claim.

## Lens back to vacuum outside; fixed k∥ vs fixed angle (2026-11-17)
- B3L reverted to vacuum cladding (Kunal: no branch cuts in the talk). |t(ω_c)|² = 0.988, |r|² = 1.4e-5 (Table 1
  rounding), |t(40)|² = 8.0e4. Medium-1 version is in ed85492.
- Fixed real k∥ with VACUUM outside is worse, not better: vacuum's light-line branch point is ON the real axis (ω = k∥),
  so its grazing waves never decay. Lens |t(10)/t(ω_c)|² = 2.1e9, 6.4e8, 1.1e6, 1.9e4, 4.3 at k∥/k₀ = 0.05, 0.1, 0.2,
  0.3, 0.5 (two contours agree). Fixed real k∥ cannot isolate the lens in any background. B3L2 png removed (code kept).
- Fixed ANGLE (plane wave from direction θ, k∥ = ω sin θ, vacuum, TM) has no light-line branch point:
  B3L3_lens_angles.png. |t(ω_c)|² = 1 at every angle (refit Medium 2), and |t(t)|² diverges at every angle:
  t = 20: 104 (0°), 93 (20°), 95 (40°), 740 (60°), 4.0e8 (70°); t = 40: 8.1e4, 6.7e4, 2.2e5. 60–70° need a smaller
  contour shift (0.12 vs 0.06 ω_r agree), so they are shown to t = 24 only; 80° unresolved (contours disagree).

## B10: bidirectional invisibility (Longhi 2016) from two-line layers settles (2026-11-19)
`exp_longhi_bidir.py` → `data/longhi_bidir.npz`; `fig_stable_gain.py longhi` → `B10_fano2_longhi_bidir.png`.
- **Target.** Longhi, Opt. Lett. 2016 (arXiv:1607.04085, `Papers/Longhi_Bidirectional_Invisibility_sKK_2016.pdf`),
  Eq. 13: ε(x) = 1 − A(x + iσ)⁻² e^{iΘx}. β = −A(x + iσ)⁻² is analytic in Im x ≥ 0 and e^{iΘx} moves its spectrum
  to k ≥ Θ, so for Θ ≥ 2k₀ nothing can back-scatter a wave from either side: R_L = R_R = 0, t = 1, every angle,
  TE and TM. Im ε takes both signs (half the layers), so it needs gain at real ω. His σk₀ = 2, Ak₀² = 1, |x| ≤ 30/k₀
  (L = 9.55 λ_r); our cos² tail window (flat on |x| ≤ 15/k₀), 955 layers (λ_r/100; 2× and 4× N identical to 3
  significant figures), η = 0.05 as B8.
- **Θ = 3k₀, not Longhi's 2k₀.** Θ = 2k₀ is the edge of his theorem: the spectral edge sits exactly at the
  back-scattering wavenumber 2k, so truncation leaks straight into R_R. Ideal staircase, R_R at real ω_r / at ω_c:
  Θ = 2k₀: 2.0e-3 / **11** (his hard cut gives 1.1e-3 at real ω, matching his Fig. 2b); Θ = 2.5k₀: 1.5e-7 / 2.6e-3;
  Θ = 3k₀: 3.9e-9 / 3.5e-6. Under the decaying drive the right-incidence Born integrand carries e^{2|k″||x|} from
  the far left tail, which decays only as 1/x², so the leak is amplified (the B2 truncation law, η·L/λ = 0.48 here).
  Moving the spectral edge away from 2k removes it. Same mechanism makes R_R grow with length at Θ = 2k₀
  (R_R(ω_c) = 1.0 at |x| ≤ 20/k₀, 11 at 30/k₀, 130 at 40/k₀).
- **Frequency domain at ω_c** (ideal = single Lorentz = two-line, by construction): R_L = 5.3e-9, R_R = 3.5e-6,
  |τ − 1| = 2.9e-6. All angles 0–89°, s and p (two-line): R_L ≤ 3.9e-8, R_R ≤ 1.2e-5, |τ − 1| ≤ 1.7e-4.
- **Two-line layers** (γ₁ = 10|ω″|, γ₂ = 4|ω″|, ρ = 0.36, `fano2_design` defaults): passive (min Im ε over real ω
  = 3e-11 ≥ 0), ω₀/ω_r ∈ [0.884, 1.154], ω_p1 ≤ 0.47 ω_r. Highest stack pole −0.098 ω_r (below the drive line at
  −0.05; the slab modes pile up against the narrow line's material poles at −0.10). **Time domain settles:** at
  t = 85, R_L = 5.31e-9, R_R = 3.54e-6, T = 1.0000003, equal to the frequency-domain values; settled by t ≈ 40–50
  (T within 1e-4 by t = 30).
- **Single-Lorentz layers** (κ = 0.5 κ_max, as B8): same ω_c response, but their layer poles form a ring around
  ω_c whose top is at −0.025 ω_r, above the drive line. **Diverges:** R_L = 1.0e3, R_R = 340, T = 320 at t = 85.
- So the two-line route is not specific to the KHP target: a second, harder target (invisible from BOTH sides,
  where B8 had R_R = 2.1) works with the same per-layer recipe, at a 2.4× longer structure. Only the profile
  parameter Θ had to move off the edge of Longhi's own theorem.
- Not done: time domain at oblique incidence; Θ = 2.5k₀ in time; η = 0.01.

## Paper storyline (agreed 2026-12-10)

One paper: all of the complex-frequency sKK work. Figures come first; their order becomes the outline.

**Novel (headline).**
- A passive **subtracted-line (two-line) medium**: a broad Lorentz line minus a narrow one, net
  passive on the real axis (Dirdal & Skaar 2013 passivity condition). It reaches Im ε(ω_c) < 0
  with **every material pole decaying faster than the drive**, so virtual gain settles in the time
  domain.
  - Undermind #1 (2026-12-09) found no prior medium-level result.
  - Its report independently shows that sums of positive-weight Lorentz lines cannot do this.
    Framing: "positive sums can't; a subtracted line can".
- **Application to gain-requiring sKK profiles** built from passive layers:
  - KHP unit transmission (R_L = 0, T = 1), Longhi bidirectional invisibility;
  - settled in the time domain, where single-Lorentz (Long-type) layers diverge.
  - Undermind #2 found no prior application.
  - "Unit transmission / one-way reflectionless without gain" is the application.

**Expected extension (supporting section, NOT a headline).**
- Thickness / Fabry–Pérot settling limit, L_th = ln(1/|r|)/g.
- The pieces are published (Undermind #3):
  - drive-vs-mode criterion: Lalanne & Wu, Xue;
  - FP decay ∝ ln(1/|r|)/L: Novitsky 2023 Eq. 5, Ismail & Gralak, Colom;
  - real-gain thickness thresholds: Dorofeenko 2012;
  - FP chains accumulating at material poles: Salfore & Mencagli 2026, Ismail & Gralak.
- Novitsky is the closest single precursor: a slab, a decaying drive, and the FP decay formula.
- Ours:
  - concrete numbers for a dispersive virtual-gain slab (2.09λ vs 2.1–2.25λ exact), time-domain
    confirmed;
  - the observation that our reflectionless sKK stacks have no FP pole near the drive;
  - the ε = 2 lossless-slab example (B7n), showing the limit is generic cavity physics.

**Language to use.**
- "All material poles below the drive line" is **necessary but not sufficient**.
- "All poles of t(ω) and r(ω) below the drive line" is **necessary and sufficient**.
- The material pole is the accumulation point of an FP chain (the "comet"; derivation below).

**Known, cite (do not claim).**
- The settling criterion itself: linear-response / Laplace-transform fact. Cite:
  - Li 2020 and Kim 2022 for complex-frequency photonics;
  - Lalanne & Wu 2026 for the QNM statement;
  - Xue 2026 for the experiment.
- Single-Lorentz instability: Guan 2023/2026, Novitsky 2023, Khurgin 2026.
- Mechanism precursor: Li 2020 (virtual PT).

**Before submission:** a full citation audit. Novitsky's thickness relevance nearly slipped through.

## Fabry–Pérot poles of a dispersive slab: chains, circles and ε zeros (rewritten 2026-12-10)
*(Two-line numbers here are for f₂/f₁ = 0.36; the 0.40 values are in "Pre-draft runs (2026-12-11)", item 0. The picture is the same.)*

Figure: `figures/chains_overlay.png` (`fig_fp_chains.py`). Builds on "Slowest slab mode vs thickness"
above (modulus condition, L_th), which it does not repeat.

**Definitions.**
- *Lorentz term*: one resonance in ε(ω) = ε_∞ + Σⱼ fⱼ/(ω₀ⱼ² − ω² − iγⱼω); fⱼ is its strength
  (signed).
- *Single-Lorentz slab* (B7 left): one term, f > 0, Long et al.'s design rule γ = |ω″|.
- *Two-line slab* (B7_fano2): two terms with a common ω₀. The *broad term* has γ₁ = 10|ω″|,
  f₁ > 0. The *subtracted (narrow) term* has γ₂ = 4|ω″| and enters as −f₂ < 0
  (f₂/f₁ = 0.36, passive since f₂/f₁ ≤ γ₂/γ₁).
- *Material pole* ω_p = Ω − iγ/2, Ω = √(ω₀² − γ²/4): where one term (and ε) → ∞. Decay rate
  γ/2. Marked × in the maps.
  - single Lorentz: 0.9997 − 0.025i;
  - broad: 0.9705 − 0.250i;
  - subtracted: 0.9972 − 0.100i (units of ω_r).
- *FP pole* ω_m: a zero of the denominator of t, order m.
- *Chain*: the FP poles converging on one × as m → ∞. Each × has its own.
- *A* = f/(2Ω): the coefficient in ε ≈ A/(ω_p − ω) near ω_p. A has the sign of f.
- *ε_reg*: ε at ω_p minus the singular piece (the background: ε_∞, the other term, and the
  smooth part of the same term).
- *Drive line*: Im ω = −|ω″| = −0.05ω_r. ω_r = 2π, c = 1, λ_r = 1.

**1. Exact pole condition.** t = (1 − r²)e^{inωL}/(1 − r²e^{2inωL}), with r = (n − 1)/(n + 1)
(Airy formula; Fresnel r at normal incidence). The denominator vanishes when e^{2inωL} = 1/r².
Taking the log adds 2πi·m (the log is multivalued):

  **n(ω) ω L − i ln r(ω) = mπ**   (≡ ω_m = mπ/(nL) + i ln r/(nL) when n is constant)

**2. Non-dispersive slab.** ω_m = mπ/(nL) + i ln r/(nL): an evenly spaced horizontal row
(spacing π/(nL)), all with one decay rate ln(1/r)/(nL), running off to ω → ∞ (B7n). Under a
real drive only Re ω_m (peak positions) and the linewidths 2|Im ω_m| matter; under a decaying drive
the decay rate decides settling.

**3. Dispersive slab, leading order (the straight ray).** As m → ∞ the left side must → ∞. i·ln r
stays bounded, so either ω → ∞ (ordinary FP family with n(∞)) or n → ∞ at finite ω, i.e. near a
material pole.
- *Near-pole form of ε.* This is a first-order Taylor expansion of the denominator
  D = ω₀² − ω² − iγω about its zero. D(ω_p) = 0, D′(ω_p) = −2ω_p − iγ = −2Ω and D″ = −2, so
  exactly D = 2Ω(ω_p − ω) − (ω − ω_p)². Keeping the first term gives ε ≈ A/(ω_p − ω), with
  relative error |ω − ω_p|/(2Ω). Equivalently: in −(ω − ω_p)(ω − ω_p′) the vanishing factor is
  kept and the smooth factor is replaced by its value, 2Ω. It is the leading Laurent term; the
  next one is ε_reg.
- n ≈ √(A/(ω_p − ω)) → ∞, r → 1, ln r ≈ −2/n → 0. Freezing the bare ω at ω_p gives
  n(ω_m)ω_pL = mπ, so

  **ω_m ≈ ω_p − A (ω_p L / mπ)²**

- *Geometry.* One fixed complex number over m², so all the dots sit on a straight line through ×
  at distances ∝ 1, ¼, ⅑, …, crowding into ×. The 1/m² is the dot spacing, not a curve shape. On a
  map the crowded dots merge into the streak.
- *Direction.* The direction of −Aω_p². With ω_p² = |ω_p|²e^{−iα}, α = 2·atan(γ/2Ω):
  - A > 0: the tail points left, tilted up by α (broad term, α ≈ 29°);
  - A < 0: it points right, tilted down by α (subtracted term, α ≈ 11°).
- *Real and imaginary parts.* ω_p² = Ω² − γ²/4 − iγΩ (Im ω_p² = −γ Re ω_p). Using AγΩ = fγ/2:
  - Re ω_m ≈ Ω − A L²(Ω² − γ²/4)/(mπ)²
  - **decay rate κ_m ≡ −Im ω_m ≈ (γ/2)(1 − f/k_m²),  k_m = mπ/L**

  So κ_m → γ/2. At finite m: f > 0 → slower than the material pole; f < 0 → faster.
  L and m enter only as k_m, the wavenumber the mode needs. A thicker slab does not move the
  curve; it only slides the integer dots along it (∝ L more dots per unit length). The tail never
  moves far from γ/2, so it is not where poles cross the drive line.

**4. Next order: the chain is a circle through ×.** Keep ε ≈ A/(ω_p − ω) + ε_reg:

  **ω_m ≈ ω_p − A / (s_m − ε_reg),  s_m = (mπ/(ω_pL))²**

- The s_m lie on a straight ray. Subtracting ε_reg shifts it, and z → 1/z maps a line that misses
  the origin onto a circle through the origin. So the FP poles lie on a circle through ×, tangent
  there to the straight ray of §3.
- **Diameter = |A|·|ω_p|²/|Im(ε_reg ω_p²)|.** The bulge is toward the real axis when
  A·Im(ε_reg ω_p²) < 0.
  - subtracted term: 0.069ω_r. A small circle, so the visible curl; top at −0.031ω_r
    (decay 0.63|ω″|), above the drive line;
  - broad term: 0.64ω_r, so it looks straight in the window;
  - single Lorentz: 0.15ω_r, but see §5.
- **The circle does not depend on L.** L only sets where the integer-m dots sit on it.
- It is the near-× form of the L → ∞ pole curve Im k(ω) = 0 (n²ω_p² real ⇔ Im(nω_p) = 0).
- *Simple estimate for the subtracted term* (small tilt). D₁(ω_p2) = −(γ₁ − γ₂)(γ₂/2 + iΩ), so
  Im ε_reg ≈ f₁/(Ω(γ₁ − γ₂)) (0.910 vs exact 0.901). Bulge height h ≈ (f₂/f₁)(γ₁ − γ₂)/2:
  0.054ω_r vs exact 0.069 (the tilt adds about 25%). Hence the top decay rate is
  κ_top ≈ γ₂/2 − (f₂/f₁)(γ₁ − γ₂)/2 = 0.92|ω″| (exact 0.63|ω″|). A deeper hole (larger f₂/f₁) or
  a wider spread γ₁ − γ₂ (less background loss at the subtracted pole) gives a bigger bulge.

**5. Where the near-pole formulas fail: face leakage.** Both drop i·ln r = i ln|r| − arg r. Since
ln|r| < 0, keeping it adds decay: leakage through the faces. It matters at low m and in thin slabs
(n ≈ 1, |r| small), and pulls the exact chain inside the circle. As L → ∞ the chain → circle.
Broad term, 1λ, Im ω_m/ω_r by approximation:

| m | circle | + full ω | + full ω + leakage | true ε, no leakage | exact |
|---|---|---|---|---|---|
| 4 | −0.224 | −0.228 | −0.235 | −0.229 | −0.236 |
| 3 | −0.176 | −0.205 | −0.236 | −0.210 | −0.235 |

Leakage is the main error and freezing ω the second; the constant-background model itself is fine.
This is why the 1λ broad chain bends down while its circle bends up. For the single-Lorentz slab
the background is nearly vacuum (ε_reg = 1.004, r ≈ 0), so the circle fails at low m. Its chain
stays within 0.002ω_r of × for m ≥ 5 and is invisible on the map.

**6. Zeros of ε also collect FP poles, but finitely many.** At a zero ω_z (two-line: 1.087 − 0.272i,
the dark spot in B7_fano2_eps_map a), n → 0 and r → −1: again a near-perfect mirror.
- ω_z itself is not a pole. Numerator and denominator both vanish ∝ n, and t → 2/(2 − iω_zL),
  which is finite.
- Nearby, ln r ≈ iπ − 2n gives n(ωL − 2i) = kπ. With ε ≈ B(ω − ω_z) (B = dε/dω = 1.59 + 0.42i):

  ω_k ≈ ω_z + n_k²/B,  n_k = kπ/(ω_zL − 2i),  k = 1, 2, …

  Matches the 5λ poles to ≲ 0.003ω_r for k ≤ 4.
- Small n needs small k (k ≪ 2L/λ), so the run is finite (∝ L). It crowds toward ω_z as k
  decreases, not as m → ∞. Residues ∝ n² (5.8e-4, 2.5e-3, 6.0e-3, 1.2e-2 for k = 1–4), so the
  closest poles are invisible.
- Decay ≈ |Im ω_z| = 5.4|ω″|: harmless.
- Pole ↔ n → ∞ ↔ r → +1 ↔ infinite chain; zero ↔ n → 0 ↔ r → −1 ↔ finite run.

**7. Check on the deck media** (B7 slab, ε(ω_c) = 1 − 0.3i, η = 0.05). "Exact" = root of §1 with
no approximation. Error = |formula − exact| / |exact − ω_p|.

| material pole (L) | m | exact ω_m/ω_r | ray error | circle error |
|---|---|---|---|---|
| single Lorentz (1λ) | 5 | 0.9983 − 0.0251i | 19% | 13% |
| | 10 | 0.9994 − 0.0250i | 4.7% | 2.7% |
| | 20 | 0.9996 − 0.0250i | 1.2% | 0.6% |
| | 40 | 0.9997 − 0.0250i | 0.3% | 0.2% |
| broad (1λ) | 5 | 0.9468 − 0.2398i | 16% | 15% |
| | 10 | 0.9653 − 0.2473i | 4.1% | 3.1% |
| | 20 | 0.9692 − 0.2493i | 1.0% | 0.7% |
| | 40 | 0.9702 − 0.2498i | 0.3% | 0.2% |
| subtracted (1λ) | 5 | 1.0065 − 0.0994i | 29% | 13% |
| | 10 | 0.9992 − 0.1003i | 7.2% | 2.7% |
| | 20 | 0.9977 − 0.1001i | 1.8% | 0.7% |
| | 40 | 0.9973 − 0.1000i | 0.5% | 0.2% |
| subtracted (5λ) | 5 | 0.9648 − 0.0642i | 490% | 10% |
| | 10 | 1.0070 − 0.0379i | 130% | 10% |
| | 20 | 1.0135 − 0.0987i | 35% | 4.6% |
| | 40 | 1.0005 − 0.1005i | 8.9% | 1.1% |

At 5λ the subtracted chain's poles m = 7–11 lie above the drive line (Im = −0.047 to −0.037ω_r):
these are the poles that make B7_fano2_thick grow.

**8. Consequences.**
1. κ_m → γ/2 whatever the sign of f. A material pole above the drive line therefore drags
   infinitely many FP poles above it: the material condition is **necessary**.
2. The low-m part of each chain (circle bulge, leakage) is L-dependent and can cross the drive
   line even when × is below it: **not sufficient**.
3. × is not a pole of t: r → 1 there, t → 0 (dark background).
4. Polariton picture: the slab samples k ≈ mπ/L; large k exists only on the matter-like branch
   at ω_p.

**9. What puts FP poles above the drive line (exact).** From "Slowest slab mode vs thickness":
every pole lies on the modulus curve L·Im k(ω) = ln|r(ω)|. On the drive line ω = x − i|ω″| this
gives a per-frequency threshold

  **L_th(x) = ln(1/|r|)/g,  g = −Im k = |ω″|·Re n − x·Im n**

- g is gain minus loss: "virtual gain" from the drive's decay (vacuum already has g = |ω″|)
  minus material absorption. ln(1/|r|) is the mirror loss. This is a laser threshold.
- The slab's threshold is min over x (first touch; actual crossing within about one FSR).
  - Two-line: min 2.01λ at x = 0.993ω_r (2.09λ at ω_c). At f₂/f₁ = 0.40: min 2.03λ at 0.994ω_r; exact
    threshold (bisection) L* = 2.151λ ("Pre-draft runs" item 2).
  - Off resonance the medium is near vacuum: g ≈ |ω″|, |r| ~ 0.005–0.06, so L_th ≈ 10–25λ (0.3ω_r:
    10λ; 2–3ω_r: 19–24λ). Not reached by our slabs.
- Virtual gain at ω_c (g(ω_c) > 0) plus passivity forces the curve Im k = 0 between ω_c and the
  real axis, so L_th is always finite for a virtual-gain slab. Near the subtracted pole that curve
  is the §4 circle.
- Knobs:
  - L sets leakage and dot density;
  - g (how much virtual gain) and |r| (face contrast) set L_th;
  - f₂/f₁ and γ₁ − γ₂ set the bulge (§4);
  - γ₂/2 > |ω″| is the necessary floor.
- Reflectionless faces (|r| → 0, sKK) push L_th → ∞, consistent with the B8 pole check.
- Refinement of "Slowest slab mode" item 5 ("stable for all L requires g ≤ 0"): this must hold at
  every frequency on the drive line. Any Lorentz medium tends to vacuum far from resonance
  (g → |ω″| > 0), so strictly no homogeneous slab is stable at all L; the far-off thresholds are
  just large (≥ 10λ here).

## Pre-draft runs (2026-12-11): f₂/f₁ = 0.40, oblique incidence, threshold, advisor items

**0. Two-line hole depth switched to f₂/f₁ = γ₂/γ₁ = 0.40** (`cfreq_lib.fano2_design`, `frac` default
0.9 → 1.0; Kunal's decision). At this depth Im ε = 0 exactly at ω = ω₀ on the real axis: the classical-EIT
limit (lossy bright oscillator + lossless dark one). It resolves the "two-line medium vs EIT" TO REVISIT.
Unless a section says otherwise, two-line numbers dated before 2026-12-11 are for 0.36.
- Unchanged: material poles (−0.25, −0.10 ω_r; set by γ₁, γ₂ only); every ε(ω_c) target; L_th at ω_c =
  2.086λ (depends only on ε(ω_c)).
- Changed: f₁ is 15–27% smaller (B7 slab 10.75 → 7.89; B8 max 17.0 → 14.3; B10 max 8.90 → 7.81).
  ω₀ spread: B8 0.885–1.155 → 0.863–1.160, B10 0.884–1.154 → 0.863–1.161. B7 ω₀ = 1.00236 ω_r
  ((ω₀² − a²)/b² = 1.89, was 1.74). Min Im ε on the real axis ≈ 1e-17–1e-8 (≥ 0; the lossless point).
- All reruns settle to the ω_c values: B7 1λ |τ(t)|/|τ_c| = 1 by t = 100; B8 (simple and random
  targets, η = 0.05 and 0.01) to 3 digits; B10 R_L = 1.3e-11, R_R = 8.8e-9, T = 1.000000, highest stack
  pole −0.0985 ω_r. 1λ slab top pole 0.9843 − 0.0628i; 5λ: 0.9923 − 0.0341i, 4 poles above the drive.
  L_th min along the drive line 2.03λ at 0.994 ω_r (was 2.01λ).
- FP-chain table (fig_fp_chains.py) at 0.40, (exact pole; ray error, circle error) — same picture as the
  0.36 table in the FP section: broad 1λ m = 5: 0.9531 − 0.2422i (16%, 14%), m = 40: 0.3%, 0.2%;
  subtracted 1λ m = 5: 1.0051 − 0.0998i (26%, 13%), m = 40: 0.4%, 0.2%; subtracted 5λ m = 5:
  0.9627 − 0.0705i (444%, 4.8%), m = 40: 7.9%, 1.1%. Subtracted A = −0.252, ε_reg = 0.899 + 0.661i;
  broad A = +0.647. Circle diameters 0.41 ω_r (broad), 0.085 ω_r (subtracted).

**1. Oblique incidence in the time domain** (`exp_oblique_td.py` → `data/oblique_td.npz`;
`fig_stable_gain.py oblique` → `B11_oblique_td.png`). B8 unit-transmission stack (two-line layers), 0–80°
in 10° steps, s and p; the pulse arrives from a fixed direction (k_x = ω sin θ at every complex ω).
- Pole check at every angle: the argument principle on A − B (the transfer-matrix denominator; its zeros
  are the poles of r_L, r_R, t) over Re ω ∈ [0.05, 4] ω_r, Im ω ∈ [−|ω″|, +0.05 ω_r] gives **0 poles above
  the drive line** at all 18 (angle, polarisation) pairs. Positive control: the 5λ homogeneous slab gives 4
  (two-line) and 6 (EIT), as exp_slab_poles.count_above.
- Time domain at t = 150 T_r equals the ω_c values at every angle: max relative deviation 7e-4 (s) and
  3e-3 (p) on R_L (absolute ~1e-13), ~1e-7 on R_R and T.
  - s: R_L 1.1e-10 (0°) … 2.4e-6 (80°), R_R 0.195 … 0.011, T 0.99953–0.99998.
  - p: R_L 7e-12 … 2.1e-6, R_R 0.171 … 0.005 (dip at 45°, the graded-medium Brewster angle), T 0.99955–0.99994.
- Single-Lorentz layers (same targets at ω_c) diverge at every angle: at t = 85, R_L = 19–360, T = 7–560.
- B10 (Longhi Θ = 3k₀, 955 layers, two-line only; `B11b_oblique_td_longhi.png`): 0 poles above the drive at
  every angle; time domain = ω_c values (max relative deviation 1e-2 on R_L ~ 1e-11, 2e-3 on R_R, 6e-8 on T).
  s: R_L 2e-12–9e-11, R_R 8e-11–3e-8; p: R_L 3e-13–8e-11, R_R 1e-11–2e-8; T = 1.000000–1.000002 (both).

**2. Thickness at threshold** (`exp_slab_threshold.py` → `data/slab_threshold.npz`; `fig_stable_gain.py
threshold` → `B7_fano2_threshold.png`). Homogeneous two-line slab, ε(ω_c) = 1 − 0.3i.
- Exact threshold (bisection on the highest pole of t crossing Im ω = −|ω″|): **L* = 2.151λ_r**; first-order
  L_th = 2.086λ (3% low).
- T(t)/T(ω_c), contour shifted to 0.9·min(|ω″|, |Im ω_top|) (exact; reaches 10³ T_r):
  | L/λ_r | top pole (ω_r) | T(t)/T(ω_c) at t = 100, 300, 600 | growth rate of T, predicted 2(|ω″| − |Im ω_top|) / fitted |
  |---|---|---|---|
  | 1 | 0.9843 − 0.0628i | 1.0003, 1.0000, 1.0000 | settles |
  | 2 | 0.9877 − 0.0509i | 1.08, 0.989, 1.036 | settles, slowly (pole 1.7% below the drive) |
  | 2.25 | 0.9989 − 0.0485i | 4.7, 396, 1.3e5 | 0.0194 / 0.0193 per T_r |
  | 2.5 | 0.9888 − 0.0468i | 18, 7.2e4, — | 0.0406 / 0.0406 |
  | 3 | 0.9897 − 0.0434i | 3.2e3, 6.2e10, — | 0.083 / 0.083 |
  | 5 | 0.9923 − 0.0341i | 1.0e11, —, — | 0.200 / 0.197 |
- Near L* the switch is in the settling TIME, not a jump: at 2λ the transient lasts ~400 T_r.

**3. Advisor items** (`exp_advisor_items.py` → `data/advisor_items.npz`; `fig_advisor_items.py` → `C*.png`).
- **a** (`C1a_no_eps2_b8.png`), B8 target, ideal staircase, (R_L, R_R, T):
  | profile | at ω_c | at real ω_r |
  |---|---|---|
  | target | 1.3e-10, 0.171, 0.9999 | 8.2e-11, 0.169, 1.0000 (needs real gain) |
  | ε″ removed | 0.045, 0.045, 0.952 | 0.045, 0.045, 0.955 |
  | ε″ → \|ε″\| | 0.034, 0.034, 0.53 | 0.037, 0.037, 0.53 |
  Time domain at ω_c (each from two-line layers; none has a pole above the drive) settles to the ω_c
  column. At ω_r the ε″-removed profile is a lossless dielectric: real-frequency drive settles to 0.045,
  0.045, 0.955. Unit transmission needs the gain half of ε″; removing ε″ costs 5% in T and opens
  R_L = 0.045 from both sides.
- **l** (`C1l_no_eps2_longhi.png`), Longhi Θ = 3k₀, (R_L, R_R, T): target 1.3e-11, 8.8e-9, 1.000000 at ω_c
  (4.5e-13, 3.9e-9, 1.000000 at ω_r, real gain needed); ε″ removed 4.8e-8, 4.8e-8, 1.0020 at ω_c (7.9e-8,
  7.9e-8, 1.0000 at ω_r); ε″ → |ε″| 3.7e-5, 3.7e-5, 0.392 (3.8e-5, 3.8e-5, 0.391 at ω_r). Time domain at ω_c
  (two-line layers) settles to the ω_c values for all three; ε″ removed at real ω_r settles to 7.9e-8, 1.0000.
  So at Θ = 3k₀ removing ε″ changes almost nothing (R ≤ 1e-7 either way); replacing it by loss costs 61% of T.
  The one-way/unit-T role of ε″ only shows at lower Θ (2k₀: R_R = 2.7e-2; item l of the feedback file).
- **b** (`C2_gamma_carrier.png`), B3a 1λ single-Lorentz slab.
  - (i) ω₀², ω_p² fixed at the B3a gain-slab values (ε(ω_c) = 1 − 0.3i at γ = |ω″|), γ swept 0.25–2.5 × 2|ω″|:
    Im ε(ω_c) changes sign exactly at γ = 2|ω″| (Im χ ∝ −(2|ω″| − γ)). The slab's slowest pole crosses the
    drive line at γ/2|ω″| = 0.983 (the FP poles sit just below the material pole). T(t = 80)/T(ω_c) =
    10²–10¹² below, 1 above ≈ 1.15. In between the pole is just below the drive line and the transient
    outlives the window; at γ = 2|ω″| itself the material pole sits ON the drive line, ε(ω_c) = −5 and
    T(ω_c) = 7e-13.
  - (ii) γ/2|ω″| = 0.5, carrier Re ω swept 0.9–1.1 ω_r along Im ω = −|ω″|: time domain exceeds T(ω) by
    10⁴–10⁷ at every carrier.
  - (iii) γ/2|ω″| = 1.5 (B3a loss slab) and the two-line slab: time domain = T(ω) at every carrier (max
    relative deviation 1.5e-11 and 9e-6). The two-line slab keeps T > 1 (virtual gain) over 0.962–1.043 ω_r (max 6.1).
- **e** (`C3_absorption_drive_line.png`), B8 stack, A = 1 − R − T: at ω_c A_L = 5.7e-5, A_R = −0.17 (both
  realisations). Two-line, drive line: A_R < 0 for 0.968–1.047 ω_r (min −0.17), A_L < 0 only in
  0.9945–0.9995 (min −7e-4); real axis A ≥ 0.19. Single Lorentz: A < 0 almost everywhere below ≈ 1.03–1.05
  ω_r on the drive line (min −0.29).
- **k** (`C4_eps_wr_side_by_side.png`): ε(y, ω_r), single Lorentz ε′ 0.96–1.22, ε″ ≤ 0.39; two-line
  ε′ 0.94–1.15, ε″ ≤ 0.27; both ε″ ≥ 0.
- **Loss–gain contrast test** (`C5_loss_gain_contrast.png`): B8 target vs ε″ → |ε″| (two-line layers for both,
  time domain at t = 150 = ideal values), strength max|χ| = 0.1–1.0. Target: T = 0.9999–1.0000, R_L
  5e-12 → 5e-10. All-loss: T = 0.88 → 0.28, R_L = 2e-3 → 0.086. B8 (0.5): 1.0000 vs 0.53.
- **m**, King/Horsley/Philbin 2017 (read 2026-12-11). Neither paper comments on ε′ < 1 or on a 4th-order pole.
  - PRL 118, 163201 (perfect transmission): "such profiles consisting of poles of order 2 or higher [so
    N₁ = 0 in Eq. (5)] exhibit zero reflection and perfect transmission regardless of their number N_j,
    weight a_j,k, or position z_j,k in the lower half plane". Gain is never named; the profiles are called
    "complex valued (i.e., have reactive and dissipative properties)", and the imaginary part is said to
    have "vanishing integral on the real line" (so it must change sign). Realisation: "Although the
    construction of such profiles represents an enormous practical challenge…"
  - J. Opt. 19, 085603 (zero R and T): "by including only double or higher order poles, we can obtain
    profiles which give perfect transmission without reflection"; the |t| = 1 / 0 < |t| < 1 / |t| = 0
    classification by the decay of χ is stated "in the absence of any singularities … and any gain in the
    material (i.e. the permittivity has non-negative imaginary part)".
  - So our points (ε′ < 1 is forced by ∫χ dx = 0; the unit-T profiles need gain at real ω) are not made
    there and are ours to state.
