# Advisor feedback on the 2026-11-17 complex-frequency sKK deck

Source: Kunal's notes from the presentation (items a–k) and the follow-up where the Longhi
results were shown (items l–n). Recorded 2026-12-07.

Slide numbers refer to the presented deck, `Presentations/2026Nov17_complex_freq_sKK.pptx` and its nativeEq
copy:

| Slide | Content |
|---|---|
| 2 | single-layer gain |
| 3 | frequency-domain sKK, B1s |
| 4 | measuring T, the L/c shift |
| 5 | lossy vs gain slab, B3s4 |
| 7 | two-line derivation |
| 8 | two-line slab, B7 |
| 9 | sKK stack time domain, B8 |
| 13 | backup: two-line parameters, B8b |

The comments predate the 2026-11-19 reflection convention change (r divided by E_inc(t − L/c)).
Some may already be partly answered. "Notes" are first reads, to be discussed. They are not
decisions.

Status key: **done** · **partial** (some numbers exist, no figure) · **open**

## From the presentation

**a) Remove ε″ from the profile (slides 3 and "10" = sKK time-domain, slide 9 in the saved deck).**
Rerun at ω_c and at ω_r to show that the loss/gain is needed for unit transmission. Status: **done
(2026-12-11)**, `figures/C1a_no_eps2_b8.png` (FINDINGS "Pre-draft runs (2026-12-11)", item a).
- Ideal profile, (R_L, R_R, T): target 1.3e-10, 0.17, 0.9999 at ω_c and 8.2e-11, 0.17, 1.0000 at ω_r
  (needs real gain there); ε″ removed 0.045, 0.045, 0.952 at ω_c and 0.045, 0.045, 0.955 at ω_r;
  ε″ → |ε″| 0.034, 0.034, 0.53 at ω_c and 0.037, 0.037, 0.53 at ω_r.
- Time domain at ω_c (each profile from two-line layers): all three settle to their ω_c values.
  At ω_r the ε″-removed profile is a plain lossless dielectric: settles to 0.045, 0.045, 0.955.
- Earlier first read, kept for reference:
- 2026-11-19 controls at ω_c, B1s target:

  | Profile | R_L | T |
  |---|---|---|
  | real part only | 0.045 | 0.95 |
  | target | 1.3e-10 | 1.0000 |

  For comparison, all-loss (|ε″|) gives T = 0.53.
- Still needed:
  - the ω_r case;
  - the time-domain version;
  - a figure.

**b) Replace slide 3 panel c (R, T vs η).** Options:
1. Fix ω_r and sweep γ through 2|ω″|, to show T switching at γ = 2|ω″|.
2. Fix γ < 2|ω″| and sweep ω_r, to test robustness in frequency (bandwidth).
3. Fix γ > 2|ω″| and repeat (ii).

Status: **done (2026-12-11)**, `figures/C2_gamma_carrier.png`, on the B3a 1λ single-Lorentz slab
(FINDINGS "Pre-draft runs", item b).
- (i) ω₀, ω_p fixed, γ swept: Im ε(ω_c) changes sign exactly at γ = 2|ω″|; the slab's slowest
  pole crosses the drive line at γ/2|ω″| = 0.983. Below: T(t = 80) exceeds T(ω_c) by 10²–10¹²;
  above ≈ 1.15: equal. In between the transient decays very slowly (pole just below the drive).
- (ii) γ/2|ω″| = 0.5, carrier swept 0.9–1.1 ω_r: diverges at every carrier (10⁴–10⁷ × T(ω)).
- (iii) γ/2|ω″| = 1.5 single Lorentz, and the two-line slab: settle to T(ω) at every carrier
  (max deviation 1.5e-11 and 9e-6).
- Note: (i) is cleanest on a single layer or a homogeneous slab, where one γ exists. In the sKK
  stack every layer has its own γ, so (i) needs a common scale factor on all γ's.

**c) Check why R_R > 1 in B1s.** Status: **done**.
- It was the reference plane. With r divided by E_inc(t − L/c) (centre-referenced), R_R = 0.17,
  flat in η.
- Slides 3 and 9 still quote the old R_R = 2.11. Text edits for Kunal (pptx not touched; R_L also changes
  with the centre reference, T does not):
  - slide 3: "R_L = 1.6×10⁻⁹, R_R = 2.11, T = 0.99994" → "R_L = 1.3×10⁻¹⁰, R_R = 0.17, T = 0.99994";
  - slide 9: "settles to R_L = 1.6×10⁻⁹, R_R = 2.11, T = 0.9999" → "settles to R_L = 1.3×10⁻¹⁰, R_R = 0.17, T = 0.9999".
  - From the 0.40 switch: slide 8 "ρ = 0.36" → "ρ = 0.40"; backup slide "ω_p2 = 0.6 ω_p1" → "ω_p2 = 0.63 ω_p1"
    (√0.40); slide 7's equation objects could not be read as text: check them for 0.36 by eye.

**d) When does this become an advantage?** Find a regime where it is useful, not just calculations
with sweeps. Small η is not useful, because it approaches vacuum. Status: **open**. Same question as (h).

**e) Plot absorption over a range around ω_c, not only at ω_c.** Status: **done (2026-12-11)**,
`figures/C3_absorption_drive_line.png`, B8 stack, single-Lorentz vs two-line layers.
- At ω_c (both): A_L = 5.7e-5 (≈ 0: unit transmission, no reflection), A_R = −0.17 (virtual gain
  seen from the right).
- Two-line: on the drive line A_R < 0 for Re ω = 0.968–1.047 ω_r (min −0.17); A_L dips below zero
  only in 0.9945–0.9995 ω_r (min −7e-4). On the real axis A ≥ 0.19 (passive).
- Single Lorentz: A < 0 almost everywhere below 1.03–1.05 ω_r on the drive line (min −0.29), with
  sharp features from its layer poles near ω_c.
- Earlier first read:
- Slide not recorded. Guess: slide 3 (or slide 2). Show A = 1 − R − T vs Re ω along the
  drive line Im ω = −|ω″|, near ω_r.
- That would show how wide the virtual-gain (A < 0) band is, rather than a single point.
- Overlaps with b(ii).

**f) Check the L/c in slide 4.** Inside the material the speed is lower (c/n), so is
E_inc(t − L/c) right? Status: **done (2026-12-11), it is right.** One line for the slide:
"E_inc(t − L/c) is what vacuum would deliver to the exit face with the slab removed; the slower
(c/n) propagation inside the slab is part of the slab's response t(ω), so T(t) → |τ(ω_c)|²." 
- First read: the reference is "slab replaced by background", so the shift is L·n_b/c, which is
  L/c in vacuum.
- The slower propagation inside the material is part of the response t(ω), not of the
  normalisation.
- Needs a clear one-line justification on the slide.

**g) Slide 5 panel f: run T(t) past 60 periods to see whether it settles.** Status: **done
(2026-12-11)**, `figures/B3s4_slab_2x3_f150.png` (original B3s4_slab_2x3.png untouched). It never
settles: T(t) = 2.6e5 at t = 60, 6.2e9 at 100, 3.1e16 at 150 (T(ω_c) = 5.8); shifted-contour and
plain synthesis agree at t = 60.
- The gain slab has a pole above the drive line, so it should keep growing. A longer window
  would show it directly.

**h) What is the impact? Find an application.** Status: **open**. Same as (d).
- This drives the paper's introduction and journal tier.

**i) Show the two-oscillator Lorentz parameters.** Status: **partial**. (B8b regenerated at f₂/f₁ = 0.40 on
2026-12-11: ω₀/ω_r 0.863–1.160, ω_p1 ≤ 0.60 ω_r, ω_p2 ≤ 0.38 ω_r.)
- The figure exists: backup slide 13 / B8b.
- Kunal wants to understand the ω₀ jumps first, the "branch cut".
- The target ε(ω_c) winds about twice across the profile. Tuning ω₀ alone winds a two-line layer
  only about 1.5 times, so the solution has to hop to another branch.
- See FINDINGS.md, "Lens replication + two-line ω₀ jumps".

**j) Application idea: scrambling of an input wave, one oscillator vs two oscillators.** Status: **open**.
- Needs interpretation. Possibly: the diverging single-oscillator response distorts (scrambles)
  a signal, while the two-oscillator one reproduces it.

**k) Show ε(ω_r) of the 4th-order-pole target for the single and the two-oscillator design, side
by side.** Status: **done (2026-12-11)**, `figures/C4_eps_wr_side_by_side.png` (same axes).
Single Lorentz: ε′ 0.96–1.22, ε″ ≤ 0.39. Two-line: ε′ 0.94–1.15, ε″ ≤ 0.27. Both ε″ ≥ 0.
- B8 panels a and d have both, in separate rows. This needs a direct comparison panel.

## From the Longhi (B10) follow-up

**l) Longhi profile without ε″, as in (a).** Does it change anything? The profile barely varies,
so the loss/gain may not matter. Status: **done (2026-12-11)**, `figures/C1l_no_eps2_longhi.png`.
Ideal and time domain (two-line layers) agree: target R_L = 1.3e-11, T = 1.000000; ε″ removed
R = 4.8e-8, T = 1.002; ε″ → |ε″| R = 3.7e-5, T = 0.39. At real ω_r the ε″-removed profile gives
R = 7.9e-8, T = 1.0000. Answer: at Θ = 3k₀ removing ε″ changes almost nothing. Earlier first read:
- 2026-11-19 controls at ω_c, Θ = 3k₀:

  | Profile | R | T |
  |---|---|---|
  | real part only | 4.8e-8 | 1.002 |
  | all-loss | 3.7e-5 | 0.39 |

- So removing ε″ changes almost nothing. Replacing it with pure loss does.
- On Kunal's oblique-incidence idea: reflection samples the profile's spectrum at 2k_z = 2k₀cos θ.
  Oblique incidence makes 2k_z smaller, which moves it further from Θ, so the profile looks *more*
  off-Bragg. B10 already shows R ≤ 5e-8 over 0–89°.
- What makes it matter is a lower Θ: at Θ = 2k₀, R_R = 2.7e-2, and at 1.5k₀, 0.35. A larger
  amplitude would also help.

**m) Did King et al. comment on ε < 1, or on the 4th-order-pole profile?** Status: **done
(2026-12-11): no to both.** Quotes in FINDINGS "Pre-draft runs", item m. They state that any sum of
poles of order ≥ 2 gives zero reflection and unit transmission (PRL Eq. 5–7), which covers the
4th-order pole without singling it out; neither paper mentions ε′ < 1 or the word "gain".
- Check `Papers/Horsley_Perfect_Transmission_2017.pdf` and
  `Papers/Horsley_Zero_Reflection_and_Transmission_2017.pdf`.

**n) "What if you send a pulse?"** Status: **open (needs interpretation)**. Guesses:
1. A real experiment cannot use an endless decaying exponential. It is a finite pulse that
   switches on and eventually ends. What happens after truncation? Our B5 "release" runs are
   related.
2. Use an ordinary pulse (e.g. Gaussian) and synthesise the complex-frequency response
   afterwards from its spectrum, as Guan 2023 does from multi-frequency data. Kozlov/Khurgin 2026
   argue this post-processing route is weaker under noise.
3. Lalanne & Wu frame complex-frequency illumination as a special case of pulse illumination.

## Next update deck (agreed 2026-12-07)

- All items above.
- EIT results.
- Thickness results (B7_pole_vs_thickness, B7_fano2_thick), including the B8 pole check:
  the reflectionless stack has no FP poles near the drive.

## Other pre-draft TODOs (agreed 2026-12-11)

Both **done 2026-12-11** (FINDINGS "Pre-draft runs (2026-12-11)", items 1–2): `figures/B11_oblique_td.png`,
`figures/B11b_oblique_td_longhi.png` (0–80°, s and p, 0 poles above the drive at every angle, time domain =
ω_c values; single Lorentz diverges at every angle), and `figures/B7_fano2_threshold.png` (exact threshold
L* = 2.151λ; 1λ and 2λ settle, 2.25–5λ grow at the predicted rates). Also done the same day: the loss–gain
contrast test (`figures/C5_loss_gain_contrast.png`) and the switch to f₂/f₁ = 0.40.

- **Oblique incidence, two-line sKK unit transmission (must).** Settled time-domain value at each
  angle (s and p), against the ω_c prediction, to show the all-angle property survives. B9 did
  angles only for EIT layers and the simple one-way target, time domain at 3 angles; nothing yet for
  the two-line unit-transmission stack. Optionally the same for B10 (Longhi), whose all-angle check
  is frequency-domain only.
- **Time domain at 2–3λ** for the homogeneous two-line slab, right at L_th (only 1λ and 5λ run).

**Later (not for the first draft):** COMSOL eigenfrequency check of the slab poles; finite
observation-window bound; B10 at Θ = 2.5k₀ and η = 0.01; Drude-media residue check.
