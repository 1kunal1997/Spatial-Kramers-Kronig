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
Rerun at ω_c and at ω_r to show that the loss/gain is needed for unit transmission. Status: **partial**.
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

Status: **open**.
- Note: (i) is cleanest on a single layer or a homogeneous slab, where one γ exists. In the sKK
  stack every layer has its own γ, so (i) needs a common scale factor on all γ's.

**c) Check why R_R > 1 in B1s.** Status: **done**.
- It was the reference plane. With r divided by E_inc(t − L/c) (centre-referenced), R_R = 0.17,
  flat in η.
- Slides 3 and 9 still quote the old R_R = 2.11.

**d) When does this become an advantage?** Find a regime where it is useful, not just calculations
with sweeps. Small η is not useful, because it approaches vacuum. Status: **open**. Same question as (h).

**e) Plot absorption over a range around ω_c, not only at ω_c.** Status: **open**.
- Slide not recorded. Guess: slide 3 (or slide 2). Show A = 1 − R − T vs Re ω along the
  drive line Im ω = −|ω″|, near ω_r.
- That would show how wide the virtual-gain (A < 0) band is, rather than a single point.
- Overlaps with b(ii).

**f) Check the L/c in slide 4.** Inside the material the speed is lower (c/n), so is
E_inc(t − L/c) right? Status: **open (likely fine)**.
- First read: the reference is "slab replaced by background", so the shift is L·n_b/c, which is
  L/c in vacuum.
- The slower propagation inside the material is part of the response t(ω), not of the
  normalisation.
- Needs a clear one-line justification on the slide.

**g) Slide 5 panel f: run T(t) past 60 periods to see whether it settles.** Status: **open (cheap)**.
- The gain slab has a pole above the drive line, so it should keep growing. A longer window
  would show it directly.

**h) What is the impact? Find an application.** Status: **open**. Same as (d).
- This drives the paper's introduction and journal tier.

**i) Show the two-oscillator Lorentz parameters.** Status: **partial**.
- The figure exists: backup slide 13 / B8b.
- Kunal wants to understand the ω₀ jumps first, the "branch cut".
- The target ε(ω_c) winds about twice across the profile. Tuning ω₀ alone winds a two-line layer
  only about 1.5 times, so the solution has to hop to another branch.
- See FINDINGS.md, "Lens replication + two-line ω₀ jumps".

**j) Application idea: scrambling of an input wave, one oscillator vs two oscillators.** Status: **open**.
- Needs interpretation. Possibly: the diverging single-oscillator response distorts (scrambles)
  a signal, while the two-oscillator one reproduces it.

**k) Show ε(ω_r) of the 4th-order-pole target for the single and the two-oscillator design, side
by side.** Status: **partial**.
- B8 panels a and d have both, in separate rows. This needs a direct comparison panel.

## From the Longhi (B10) follow-up

**l) Longhi profile without ε″, as in (a).** Does it change anything? The profile barely varies,
so the loss/gain may not matter. Status: **partial**.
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

**m) Did King et al. comment on ε < 1, or on the 4th-order-pole profile?** Status: **open**.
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

- **Oblique incidence, two-line sKK unit transmission (must).** Settled time-domain value at each
  angle (s and p), against the ω_c prediction, to show the all-angle property survives. B9 did
  angles only for EIT layers and the simple one-way target, time domain at 3 angles; nothing yet for
  the two-line unit-transmission stack. Optionally the same for B10 (Longhi), whose all-angle check
  is frequency-domain only.
- **Time domain at 2–3λ** for the homogeneous two-line slab, right at L_th (only 1λ and 5λ run).

**Later (not for the first draft):** COMSOL eigenfrequency check of the slab poles; finite
observation-window bound; B10 at Θ = 2.5k₀ and η = 0.01; Drude-media residue check.
