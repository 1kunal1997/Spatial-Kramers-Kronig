"""B7n (2026-12-09): the settling limit is generic cavity physics, not a feature of virtual gain.

A plain lossless, NON-dispersive slab (eps = 2, vacuum both sides) under the decaying drive
w_c = w_r(1 - i eta), eta = 0.05. No material poles and no gain anywhere.

  a: decay rate of its Fabry-Perot poles vs thickness L. All FP poles of a symmetric
     nondispersive slab share one decay rate, |Im w_FP| = ln(1/r) / (n L) (c = 1), with
     r = (n-1)/(n+1). The drive decays at |w''| = eta w_r. They cross at
     L_th = ln(1/r) / (n eta w_r) = 3.97 lam_r.
  b: T(t) = |E_out(t)|^2 / |E_inc(t - L/c)|^2 for L = 2 lam_r (settles to T(w_c), dotted) and
     L = 6 lam_r (FP modes outlive the drive, so T(t) keeps growing and never reaches T(w_c)).

Exact closed form t(w) = (1 - r^2) e^{i n w L} / (1 - r^2 e^{2 i n w L}); time domain by the same
TMM+FFT synthesis as every other figure (cfreq_lib.complex_response_shifted).
New script (not a new block in fig_stable_gain.py) because it has no dispersive layers and no
data file; it runs in a few seconds.
Run: python theory/cfreq_skk/fig_nondispersive_slab.py
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
import numpy as np
import matplotlib.pyplot as plt
import cfreq_lib as cf
import theory.skk_fig_common as C

C.apply_style()
OUT = os.path.join(_HERE, 'figures')
EPS, ETA = 2.0, 0.05
N_IDX = np.sqrt(EPS)
R = (N_IDX - 1) / (N_IDX + 1)
THICK = (2.0, 6.0)
DT, NT, T0, T_ON = 1 / 32, 2 ** 17, 2.0, 10.0
T_MAX = 80.0


def tau(w, L):
    """tau = t e^{-i w L}: transmission relative to the same length of vacuum (c = 1)."""
    ph = np.exp(1j * N_IDX * w * L)
    return (1 - R ** 2) * ph / (1 - R ** 2 * ph ** 2) * np.exp(-1j * w * L)


if __name__ == '__main__':
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag)
    L_th = np.log(1 / R) / (N_IDX * b)
    Ls = np.linspace(0.5, 10, 400)
    g_fp = np.log(1 / R) / (N_IDX * Ls)                      # |Im w_FP|
    print(f'eps = {EPS}, r = {R:.4f}, L_th = {L_th:.3f} lam_r')

    fig, axs, _ = C.panel_grid(1, 2, margin_l=0.47)
    ax_a, ax_b = axs[0]
    ax_a.plot(Ls, g_fp / a, color=C.C_T, lw=C.LW_THIN, label='Fabry–Pérot modes')
    ax_a.axhline(b / a, color='k', lw=C.LW_GUIDE, ls='--', label=r"drive, $|\omega''|$")
    ax_a.axvline(L_th, color='gray', lw=C.LW_GUIDE, ls=':')
    ax_a.text(L_th + 0.2, 0.2, rf'$L_{{\rm th}} = {L_th:.2f}\lambda_r$', fontsize=6)
    ax_a.set_xlim(0.5, 10); ax_a.set_ylim(0, 0.25)
    ax_a.set_xlabel(r'slab thickness $L/\lambda_r$')
    ax_a.set_ylabel(r'decay rate $|{\rm Im}\,\omega|/\omega_r$')
    ax_a.legend(loc='upper right', fontsize=5)

    tt = np.arange(NT) * DT
    cols = {2.0: C.C_T, 6.0: '#8B0000'}
    for L in THICK:
        gL = np.log(1 / R) / (N_IDX * L)
        c = 0.9 * min(b, gL)                                 # contour below every pole: exact
        dcx, o = cf.complex_response_shifted(lambda w, L=L: tau(w, L), tt, ETA, T_ON, T0, c)
        with np.errstate(all='ignore'):
            T = np.abs(o / dcx) ** 2
        keep = (tt - T0 > 1) & (tt - T0 <= T_MAX)
        Tc = abs(tau(wc, L)) ** 2
        ax_b.semilogy((tt - T0)[keep], T[keep], color=cols[L], lw=C.LW_THIN,
                      label=rf'$L = {L:g}\lambda_r$')
        ax_b.axhline(Tc, color=cols[L], lw=C.LW_GUIDE, ls=':')
        i = lambda s: np.searchsorted(tt - T0, s)
        print(f'L = {L:g} lam: |Im w_FP|/|w\'\'| = {gL / b:.3f}, T(w_c) = {Tc:.4g}, '
              f'T(t) at 20, 40, 60, 80 T_r: ' + ' '.join(f'{T[i(s)]:.4g}' for s in (20, 40, 60, 80)))
    ax_b.set_xlim(0, T_MAX)
    ax_b.set_xlabel(r'time after turn-on ($T_r$)')
    ax_b.set_ylabel(r'$T(t)$')
    ax_b.set_ylim(1e-2, 1e8)
    ax_b.legend(loc='upper left', fontsize=5)
    C.label_panels(fig, [(ax_a, 'a'), (ax_b, 'b')])
    C.save(fig, os.path.join(OUT, 'B7n_nondispersive_slab.png'))
    print('saved figures/B7n_nondispersive_slab.png')
