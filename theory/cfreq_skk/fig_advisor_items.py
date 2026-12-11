"""Figures for the advisor items of 2026Nov17_feedback.md (a, b, e, k, l) and the loss-gain contrast
test. Reads data/advisor_items.npz (exp_advisor_items.py); no physics computed here.
  python theory/cfreq_skk/fig_advisor_items.py            # all
  python theory/cfreq_skk/fig_advisor_items.py a          # C1a_no_eps2_b8.png    (item a)
  python theory/cfreq_skk/fig_advisor_items.py l          # C1l_no_eps2_longhi.png (item l)
  python theory/cfreq_skk/fig_advisor_items.py b          # C2_gamma_carrier.png  (item b)
  python theory/cfreq_skk/fig_advisor_items.py e          # C3_absorption_drive_line.png (item e)
  python theory/cfreq_skk/fig_advisor_items.py k          # C4_eps_wr_side_by_side.png (item k)
  python theory/cfreq_skk/fig_advisor_items.py contrast   # C5_loss_gain_contrast.png
"""
import sys, os, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
import numpy as np
import matplotlib.pyplot as plt
import theory.skk_fig_common as C

C.apply_style()
OUT = os.path.join(_HERE, 'figures')
D = np.load(os.path.join(_HERE, 'data', 'advisor_items.npz'))
M = json.loads(str(D['meta']))
C_GRAY = '#7f7f7f'
VLAB = {'target': 'target', 'real': r"$\epsilon''$ removed", 'loss': r"$\epsilon''\to|\epsilon''|$"}
VLS = {'target': '-', 'real': '--', 'loss': ':'}


def fig_profiles(sname):
    """Items a (sname 'b8') / l ('b10'). a: R_L, R_R, T of the ideal staircase at w_c (filled) and at
    real w_r (open), for the target, eps'' removed and eps'' -> |eps''|. b, c: time domain at w_c,
    each profile built from two-line layers: T(t) (b) and R_L(t) (c); dotted = w_c values. Gray: the
    eps''-removed profile (a lossless dielectric) under a real-frequency drive at w_r."""
    m = M[sname]; t = D[f'{sname}_t']
    gap = C.YLABEL_W_IN + C.CENTER_GAP_IN
    fig, axs, _ = C.panel_grid(1, 3, width_in=7.5, margin_l=0.5, col_gap=gap, margin_t=C.LAYOUT_PAD_IN + 0.16)
    ax_a, ax_b, ax_c = axs[0]
    for i, v in enumerate(('target', 'real', 'loss')):
        for dx, key, filled in ((-0.13, 'wc', True), (0.13, 'wr', False)):
            for j, (col, mk) in enumerate(((C.C_R, 'o'), (C.C_R, '^'), (C.C_T, 's'))):
                val = max(m[v]['fd'][key][j], 1e-14)
                ax_a.plot([i + dx], [val], marker=mk, color=col, mfc=col if filled else 'w', ms=4, ls='none')
    ax_a.set_yscale('log'); ax_a.set_xlim(-0.5, 2.5); ax_a.set_ylim(1e-14 if sname == 'b10' else 1e-12, 5)
    ax_a.set_xticks([0, 1, 2]); ax_a.set_xticklabels([VLAB[v] for v in ('target', 'real', 'loss')], fontsize=6)
    ax_a.set_ylabel(r'$R_L,\ R_R,\ T$')
    for lab, mk, col in ((r'$R_L$', 'o', C.C_R), (r'$R_R$', '^', C.C_R), (r'$T$', 's', C.C_T)):
        ax_a.plot([], [], marker=mk, color=col, ls='none', ms=4, label=lab)
    ax_a.plot([], [], marker='o', color='k', ls='none', ms=4, label=r'at $\omega_c$')
    ax_a.plot([], [], marker='o', color='k', mfc='w', ls='none', ms=4, label=r'at real $\omega_r$')
    ax_a.legend(loc='lower right', fontsize=4.5, ncol=1)
    ax_a.set_title('ideal profile (frequency domain)', fontsize=7)
    msk = t > 1
    for ax, k, col, j in ((ax_b, 'tauL', C.C_T, 2), (ax_c, 'rL', C.C_R, 0)):
        for v in ('target', 'real', 'loss'):
            (ax.plot if k == 'tauL' else ax.semilogy)(t[msk], D[f'{sname}_{v}_td_{k}'][msk] ** 2, color=col, ls=VLS[v],
                                                      lw=C.LW_MAIN, label=VLAB[v])
            ax.axhline(m[v]['fd']['wc'][j], color=col, ls=':', lw=C.LW_GUIDE)
        (ax.plot if k == 'tauL' else ax.semilogy)(t[msk], D[f'{sname}_real_wr_td_{k}'][msk] ** 2, color=C_GRAY, lw=C.LW_THIN,
                    label=r"$\epsilon''$ removed, real $\omega_r$")
        ax.set_xlim(0, 150); ax.set_xlabel(r'time after turn-on ($T_r$)')
    ax_b.set_ylabel(r'$T(t)$'); ax_c.set_ylabel(r'$R_L(t)$')
    ax_b.set_ylim(0, 1.2); ax_c.set_ylim(1e-13 if sname == 'b10' else 1e-11, 1)
    ax_b.set_title(r'time domain, two-line layers at $\omega_c$', fontsize=7)
    ax_c.set_title(r'time domain, two-line layers at $\omega_c$', fontsize=7)
    ax_b.legend(loc='lower right', fontsize=4.5)
    C.label_panels(fig, [(ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c')])
    C.save(fig, os.path.join(OUT, 'C1a_no_eps2_b8.png' if sname == 'b8' else 'C1l_no_eps2_longhi.png'))
    for v in ('target', 'real', 'loss'):
        print(f'{sname} {v}: ideal w_c ' + ', '.join(f'{x:.3g}' for x in m[v]['fd']['wc']) + '; w_r '
              + ', '.join(f'{x:.3g}' for x in m[v]['fd']['wr']) + f'; two-line t={m[v]["td_at"]:g}: '
              + ', '.join(f'{x:.4g}' for x in m[v]['td']))
    print(f'{sname} eps\'\' removed at real w_r, time domain t=150: ' + ', '.join(f'{x:.4g}' for x in m['real_wr_td']))


def fig_b():
    """Item b, single-Lorentz 1 lam_r slab. a: resonance and strength fixed (B3a gain slab), damping
    swept: T(t) read at t = 80 T_r over the frequency-domain T(w_c) (1 = settled); dotted line at
    gamma = 2|w''|, gray band = the slab's slowest pole above the drive line. b, c: carrier Re w swept
    along the drive line: line = T(w) on the drive line, markers = time domain (b: gamma/2|w''| = 0.5,
    read at 80 T_r; c: gamma/2|w''| = 1.5, and the two-line slab, read at 150 T_r)."""
    m = M['b']
    gap = C.YLABEL_W_IN + C.CENTER_GAP_IN
    fig, axs, _ = C.panel_grid(1, 3, width_in=7.5, margin_l=0.5, col_gap=gap, margin_t=C.LAYOUT_PAD_IN + 0.16)
    ax_a, ax_b, ax_c = axs[0]
    R = D['b_i']
    gx = m['i']['gamma_where_top_pole_crosses']
    ax_a.axvspan(R[0, 0], gx, color=C_GRAY, alpha=0.15, lw=0)
    ax_a.semilogy(R[:, 0], R[:, 4] / R[:, 3], color=C.C_T, marker='o', ms=2.5, lw=C.LW_THIN)
    ax_a.axhline(1, color='k', ls=':', lw=C.LW_GUIDE); ax_a.axvline(1, color='k', ls='--', lw=C.LW_GUIDE)
    ax_a.text(0.3, 3e-2, 'slowest slab pole\nabove the drive line', fontsize=5, color=C_GRAY)
    ax_a.set_xlim(R[0, 0], R[-1, 0]); ax_a.set_ylim(1e-2, 1e14)
    ax_a.set_xlabel(r"damping $\gamma/2|\omega''|$"); ax_a.set_ylabel(r'$T(t=80\,T_r)\,/\,T(\omega_c)$')
    ax_a.set_title(r'fixed $\omega_0,\ \omega_p$; damping swept', fontsize=7)
    xf = D['b_xf']
    ax_b.semilogy(xf, D['b_fd_lor_gain'], color=C.C_T, lw=C.LW_MAIN, label=r'$T(\omega)$ on the drive line')
    q = D['b_td_lor_gain']
    ax_b.plot(q[:, 0], q[:, 1], marker='o', color=C.C_T, mfc='w', ms=3, ls='none', label=r'time domain, $t=80\,T_r$')
    ax_b.set_ylim(1e-2, 1e10); ax_b.legend(loc='upper left', fontsize=4.5)
    ax_b.set_title(r"single Lorentz, $\gamma/2|\omega''|=0.5$", fontsize=7)
    for nm, ls, lab in (('lor_loss', '-', r"single Lorentz, $\gamma/2|\omega''|=1.5$"),
                        ('fano2', '--', r"two-line, $\gamma_{1,2}/2|\omega''|=5,\,2$")):
        ax_c.semilogy(xf, D[f'b_fd_{nm}'], color=C.C_T, ls=ls, lw=C.LW_MAIN, label=lab)
        q = D[f'b_td_{nm}']
        ax_c.plot(q[:, 0], q[:, 1], marker='o', color=C.C_T, mfc='w', ms=3, ls='none')
    ax_c.plot([], [], marker='o', color=C.C_T, mfc='w', ms=3, ls='none', label=r'time domain, $t=150\,T_r$')
    ax_c.set_ylim(1e-2, 1e2); ax_c.legend(loc='upper left', fontsize=4.5)
    ax_c.set_title(r"$\gamma>2|\omega''|$", fontsize=7)
    for ax in (ax_b, ax_c):
        ax.axvline(1, color='k', ls=':', lw=C.LW_GUIDE)
        ax.set_xlim(0.9, 1.1); ax.set_xlabel(r"carrier Re $\omega/\omega_r$ (Im $\omega=-|\omega''|$)")
        ax.set_ylabel(r'$T$')
    C.label_panels(fig, [(ax_a, 'a'), (ax_b, 'b'), (ax_c, 'c')])
    C.save(fig, os.path.join(OUT, 'C2_gamma_carrier.png'))
    print('b:', {k: v for k, v in m.items()})


def fig_e():
    """Item e: A = 1 - R - T of the B8 stack along the drive line Im w = -|w''| (red) and on the real
    axis (gray), for left (solid) and right (dashed) incidence; a single-Lorentz layers, b two-line
    layers. Same target eps(y, w_c) in both, so the two agree at w_c (star)."""
    x = D['e_x']
    fig, axs, _ = C.panel_grid(1, 2, margin_l=0.47, margin_t=C.LAYOUT_PAD_IN + 0.16)
    for ax, nm, ttl in ((axs[0][0], 'lorentz', 'single Lorentz layers'), (axs[0][1], 'fano2', 'two-line layers')):
        ax.plot(x, D[f'e_{nm}_drive_AL'], color=C.C_A, lw=C.LW_MAIN, label=r'$A_L$, drive line')
        ax.plot(x, D[f'e_{nm}_drive_AR'], color=C.C_A, ls='--', lw=C.LW_MAIN, label=r'$A_R$, drive line')
        ax.plot(x, D[f'e_{nm}_real_AL'], color=C_GRAY, lw=C.LW_THIN, label=r'$A_L$, real axis')
        ax.plot(x, D[f'e_{nm}_real_AR'], color=C_GRAY, ls='--', lw=C.LW_THIN, label=r'$A_R$, real axis')
        ax.axhline(0, color='k', lw=C.LW_GUIDE, ls=':'); ax.axvline(1, color='k', lw=C.LW_GUIDE, ls=':')
        for k in ('A_L_at_wc', 'A_R_at_wc'):
            ax.plot([1], [M['e'][nm][k]], marker='*', color='c', ms=6, ls='none', zorder=5)
        ax.set_xlim(0.8, 1.2); ax.set_ylim(-1.5, 1.05)
        ax.set_xlabel(r'Re $\omega/\omega_r$'); ax.set_ylabel(r'$A=1-R-T$')
        ax.set_title(ttl, fontsize=7)
    axs[0][0].legend(loc='lower left', fontsize=4.5)
    C.label_panels(fig, [(axs[0][0], 'a'), (axs[0][1], 'b')])
    C.save(fig, os.path.join(OUT, 'C3_absorption_drive_line.png'))
    print('e:', M['e'])


def fig_k():
    """Item k: eps(y, w_r) of the B8 layers at the real frequency w_r, single Lorentz (a) and two-line
    (b), same axes. Both hit the same eps(y, w_c) (B8 a)."""
    y = D['k_y']
    fig, axs, _ = C.panel_grid(1, 2, has_twin=True, margin_l=0.47, margin_r=C.YLABEL_W_IN + 0.12,
                               margin_t=C.LAYOUT_PAD_IN + 0.16)
    for ax, nm, ttl in ((axs[0][0], 'lorentz', r'single Lorentz layers, real $\omega_r$'),
                        (axs[0][1], 'fano2', r'two-line layers, real $\omega_r$')):
        e = D[f'k_eps_wr_{nm}']
        axr = C.profile_panel(ax, y, e.real, e.imag, xlabel=r'$y/\lambda_r$', ylab_im=r"$\epsilon''(y,\omega_r)$",
                              xlim=(-1, 1))
        ax.set_ylabel(r"$\epsilon'(y,\omega_r)$", color=C.C_EPS_RE)
        ax.set_ylim(0.9, 1.25); axr.set_ylim(-0.02, 0.42)
        axr.axhline(0, color='gray', lw=C.LW_GUIDE, ls=':')
        ax.set_title(ttl, fontsize=7)
    C.label_panels(fig, [(axs[0][0], 'a'), (axs[0][1], 'b')])
    C.save(fig, os.path.join(OUT, 'C4_eps_wr_side_by_side.png'))
    print('k:', M['k'])


def fig_contrast():
    """Loss-gain contrast test: the B8 target (gain regions at w_c) against the same profile with
    eps'' -> |eps''| (loss only), vs profile strength chi_max (B8 uses 0.5). a: T, b: R_L. Lines =
    ideal staircase at w_c; markers = two-line layers in the time domain at t = 150 T_r."""
    Q = D['contrast']; cm = Q[:, 0]
    fig, axs, _ = C.panel_grid(1, 2, margin_l=0.47, margin_t=C.LAYOUT_PAD_IN + 0.16)
    ax_a, ax_b = axs[0]
    for off, v in ((1, 'target'), (8, 'loss')):
        ls = VLS[v]
        ax_a.plot(cm, Q[:, off + 2], color=C.C_T, ls=ls, lw=C.LW_MAIN, label=VLAB[v])
        ax_a.plot(cm, Q[:, off + 5], marker='o', color=C.C_T, mfc='w', ms=3, ls='none')
        ax_b.semilogy(cm, Q[:, off], color=C.C_R, ls=ls, lw=C.LW_MAIN, label=VLAB[v])
        ax_b.plot(cm, Q[:, off + 3], marker='o', color=C.C_R, mfc='w', ms=3, ls='none')
    ax_a.plot([], [], marker='o', color=C.C_T, mfc='w', ms=3, ls='none', label='time domain')
    ax_a.set_ylim(0, 1.05); ax_a.set_ylabel(r'$T$ at $\omega_c$'); ax_a.legend(loc='lower left', fontsize=5)
    ax_b.set_ylim(1e-13, 1); ax_b.set_ylabel(r'$R_L$ at $\omega_c$')
    for ax in (ax_a, ax_b):
        ax.axvline(0.5, color='k', ls=':', lw=C.LW_GUIDE)
        ax.set_xlim(0.05, 1.0); ax.set_xlabel(r"profile strength $\max|\chi(y,\omega_c)|$")
    C.label_panels(fig, [(ax_a, 'a'), (ax_b, 'b')])
    C.save(fig, os.path.join(OUT, 'C5_loss_gain_contrast.png'))
    for r in Q:
        print(f'contrast chi_max={r[0]:.1f}: target T={r[3]:.4f} (td {r[6]:.4f}) R_L={r[1]:.2e}; '
              f'all-loss T={r[10]:.4f} (td {r[13]:.4f}) R_L={r[8]:.2e}; n above {r[7]:g}/{r[14]:g}')


FIGS = {'a': lambda: fig_profiles('b8'), 'l': lambda: fig_profiles('b10'), 'b': fig_b, 'e': fig_e, 'k': fig_k,
        'contrast': fig_contrast}
if __name__ == '__main__':
    for nm in (sys.argv[1:] or list(FIGS)):
        FIGS[nm]()
