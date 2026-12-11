"""Thickness at threshold (2026-12-11, pre-draft TODO): the homogeneous two-line slab with
eps(w_c) = 1 - 0.3i (B7's slab, eta = 0.05) in the time domain at L = 1, 2, 2.25, 2.5, 3, 5 lam_r,
around the Fabry-Perot threshold L_th = ln(1/|r|)/g = 2.09 lam_r (first order; FINDINGS "Slowest slab
mode vs thickness").

  1. exact threshold L*: bisection on the highest pole of t(w) (exp_slab_poles.top_pole) crossing the
     drive line Im w = -eta w_r;
  2. T(t) / T(w_c), T(t) = |t(t)/t_free(t)|^2 (closed-form slab t, exp_slab_poles.t_of). The Fourier
     contour is shifted to Im w = -0.9 min(|b|, |Im w_top|): exact (it stays above every pole) and it
     keeps double precision for ~10^3 T_r, needed because just above threshold the growth rate
     2(|b| - |Im w_top|) is tiny. Below threshold the ratio settles to 1; above it grows as
     e^{2(|b| - |Im w_top|) t}.
Writes data/slab_threshold.npz (+ meta). Figure: fig_stable_gain.py threshold (B7_fano2_threshold.png).
  python theory/cfreq_skk/exp_slab_threshold.py      (~1 min)
"""
import sys, os, json, warnings
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np
import cfreq_lib as cf
import exp_stable_gain as E
import exp_slab_poles as S

warnings.filterwarnings('ignore', category=RuntimeWarning)
ETA = 0.05
LS = (1.0, 2.0, 2.25, 2.5, 3.0, 5.0)
DT, NT = 1 / 16, 2 ** 15                      # 2048 T_r window; carrier at 1/16 of Nyquist
T_MAX = 1000.0


if __name__ == '__main__':
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag)
    nm = 'fano2'
    p = E.designs(np.array([E.EPS_SLAB - 1]), wc)[nm]
    sx, sy = np.linspace(*S.SW_X), np.linspace(*S.SW_Y)
    top = lambda L: S.top_pole(nm, p, L, sx, sy, a)
    lo, hi = 2.0, 2.25                         # sweep: below at 2.125? -> bracket checked here
    assert top(lo).imag < -ETA < top(hi).imag, (top(lo), top(hi))
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if top(mid).imag < -ETA:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    L_star = 0.5 * (lo + hi)
    print(f'exact threshold L* = {L_star:.5f} lam_r (first order 2.086); top pole there {top(L_star):.5f}', flush=True)

    data, meta = {}, dict(eta=ETA, Ls=list(LS), L_star=L_star, dt=DT, nt=NT)
    t = np.arange(NT) * DT
    keep = (t - E.T0 >= 0) & (t - E.T0 <= T_MAX)
    data['t'] = (t - E.T0)[keep][::4]
    for L in LS:
        wt = top(L)
        tau_c = abs(cf.rt(E.MODELS[nm]([wc], p), np.array([L]), [wc])['tauL'][0])
        c = 0.9 * min(b, abs(wt.imag) * a)
        fn = lambda w, L=L: S.t_of(nm, p, L, w) * np.exp(-1j * w * L)
        dcx, o = cf.complex_response_shifted(fn, t, ETA, E.T_ON, E.T0, c)
        T = (np.abs(o / dcx) / tau_c) ** 2
        t_valid = min(T_MAX, np.log(1e12) / (b - c))      # shifted drive > 1e-12 of its peak
        T[(t - E.T0) > t_valid] = np.nan
        data[f'T_L{L:g}'] = T[keep][::4]
        rate = 2 * (b - abs(wt.imag) * a)               # predicted growth rate of T(t) (> 0 above L*)
        tt = data['t']; Tk = data[f'T_L{L:g}']
        sel = (tt > 0.6 * t_valid) & (tt < t_valid)
        fit = np.polyfit(tt[sel], np.log(Tk[sel]), 1)[0] if rate > 0 else np.nan
        meta[f'L{L:g}'] = dict(top_pole=[wt.real, wt.imag], T_wc=tau_c ** 2, contour_shift_over_b=c / b,
                               t_valid=t_valid,
                               rate_pred=rate, rate_fit=fit,
                               T_over_Tc_at={str(s): float(Tk[np.searchsorted(tt, s)]) for s in (50, 100, 150, 300, 600, 999) if s <= t_valid})
        print(f'L = {L:g}: top pole {wt.real:.4f}{wt.imag:+.5f}i (drive -{ETA}); T(w_c) = {tau_c ** 2:.4g}; valid to t = {t_valid:.0f}; '
              f'T(t)/T(w_c) at t=50,100,150,300,600,1000: '
              + ' '.join(f'{Tk[np.searchsorted(tt, s)]:.4g}' for s in (50, 100, 150, 300, 600, 999))
              + (f'; growth rate predicted {rate:.4g}/T_r, fitted {fit:.4g}/T_r' if rate > 0 else ''), flush=True)
    data['meta'] = json.dumps(meta)
    np.savez_compressed(os.path.join(_HERE, 'data', 'slab_threshold.npz'), **data)
    print('saved data/slab_threshold.npz')
