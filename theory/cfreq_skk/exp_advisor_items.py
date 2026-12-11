"""Advisor items a, b, e, k, l (2026Nov17_feedback.md) and the loss-gain contrast test (2026-12-11).
All two-line layers are cfreq_lib.fano2_design (f2/f1 = 0.40); eta = 0.05 unless stated.

  a  B8 4th-order-pole target (exp_stable_gain.SIMPLE) with eps'' removed (real part only) and with
     eps'' -> |eps''| (all loss), against the target. Frequency domain: the ideal (non-dispersive)
     staircase at w_c and at real w_r. Time domain at w_c: each profile built from two-line layers.
     Time domain at real w_r: the eps''-removed profile is an ordinary lossless dielectric (no gain,
     no loss), run with a real-frequency drive. (The target needs real gain at w_r: no passive
     realisation exists, so it has frequency-domain values only.)
  l  the same for the Longhi target of B10 (exp_longhi_bidir.LONGHI, Theta = 3 k0).
  b  single-Lorentz 1 lam_r slab (B3a/B3s): (i) fixed resonance and strength (those of the B3a gain
     slab, eps(w_c) = 1 - 0.3i at gamma = |w''|), damping swept through gamma = 2|w''|; (ii) carrier
     Re w swept along the drive line Im w = -|w''| at gamma/2|w''| = 0.5 (B3a gain slab); (iii) the
     same at gamma/2|w''| = 1.5 (B3a loss slab) and for the two-line B7 slab (gamma1, gamma2 > 2|w''|).
     T(w) on the drive line vs the time-domain T(t) read at a fixed time.
  e  A = 1 - R - T along the drive line, Re w in [0.8, 1.2] w_r, for the B8 stack from single-Lorentz
     and two-line layers (left and right incidence), and on the real axis for the same stacks.
  k  eps(y, w_r) of the single-Lorentz and two-line B8 layers (side by side in the figure).
  contrast  B8 target vs its all-loss version vs profile strength chi_max (target 0.5): T, R_L at w_c,
     ideal staircase and time domain (two-line layers).
Time domain: T(t) = |tau(t)|^2 (transmission relative to free propagation), R = |r(t)|^2 centre-
referenced (cfreq_lib.rt). The Fourier contour is shifted to Im w = -0.9|w''| when the argument
principle (exp_oblique_td.count_above) finds no pole of the stack above the drive line, else it stays
on the real axis and the value is read at t = 80 T_r (drive still > 1e-11 of its peak).
Writes data/advisor_items.npz (+ meta JSON). Figures: fig_advisor_items.py.
  python theory/cfreq_skk/exp_advisor_items.py [a] [l] [b] [e] [k] [contrast]
"""
import sys, os, json, time, subprocess, warnings
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np
import cfreq_lib as cf
import exp_stable_gain as E
import exp_slab_poles as S
import exp_oblique_td as X

warnings.filterwarnings('ignore', category=RuntimeWarning)
ETA = 0.05
DT, NT = E.DT, E.NT
T_READ_STABLE, T_READ_UNSTABLE = 150.0, 80.0
KEEP_T = 200.0
VARIANTS = ('target', 'real', 'loss')                    # eps'' as is / removed / -> |eps''|


def variant(chi, v):
    return {'target': chi, 'real': chi.real + 0j, 'loss': chi.real + 1j * np.abs(chi.imag)}[v]


def td(resp_fn, wcar, c, t_stop=None):
    """(t - T0, |out/drive|) of the complex output for a drive ramp * e^{-i wcar (t - T0)} (any carrier
    and decay, wcar = x - i b), Fourier contour at Im w = -c (cfreq_lib.complex_response_shifted with
    a free carrier). t_stop: C-inf turn-off (needed for a non-decaying drive, else the FFT wraps)."""
    t = np.arange(NT) * DT; tt = t - E.T0
    b, ar = -wcar.imag, wcar.real
    env = cf._ramp(tt, E.T_ON, 'planck') * np.exp(-(b - c) * np.clip(tt, 0, None))
    if t_stop is not None:
        env = env * (1 - cf._ramp(tt - t_stop, E.T_ON, 'planck'))
    dc, ds = env * np.cos(ar * tt), env * np.sin(ar * tt)
    w = cf.rfft_omega(NT, DT) - 1j * c
    R = resp_fn(w)
    out = {}
    for k, resp in R.items():
        f = lambda x: np.fft.irfft(np.fft.rfft(x) * np.conj(resp), n=NT)
        out[k] = np.abs((f(dc) - 1j * f(ds)) / (dc - 1j * ds))
    return tt, out


def stack_resp(eps_fn, p, d):
    return lambda w: {k: v for k, v in cf.rt_model(eps_fn, p, d, w).items() if k in ('rL', 'rR', 'tauL')}


def read(tt, out, tr):
    i = np.searchsorted(tt, tr)
    return [float(out['rL'][i] ** 2), float(out['rR'][i] ** 2), float(out['tauL'][i] ** 2)]


def section_profiles(sname, data, meta):
    """a (sname 'b8') or l ('b10')."""
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag)
    chi, d, _ = X.structure(sname)
    m = meta.setdefault(sname, {})
    keep = None
    for v in VARIANTS:
        c_ = variant(chi, v)
        oc, orr = cf.rt(1 + c_, d, [wc]), cf.rt(1 + c_, d, [a + 0j])
        fd = {'wc': [abs(oc['rL'][0]) ** 2, abs(oc['rR'][0]) ** 2, abs(oc['tauL'][0]) ** 2],
              'wr': [abs(orr['rL'][0]) ** 2, abs(orr['rR'][0]) ** 2, abs(orr['tauL'][0]) ** 2]}
        p = cf.fano2_design(c_, wc)
        nab = X.count_above(cf.eps_fano2, p, d, 0.0, 's', ETA)
        c = 0.9 * b if nab == 0 else 0.0
        tt, out = td(stack_resp(cf.eps_fano2, p, d), wc, c)
        tr = T_READ_STABLE if c > 0 else T_READ_UNSTABLE
        keep = (tt >= 0) & (tt <= KEEP_T)
        data[f'{sname}_t'] = tt[keep][::E.KEEP]
        for k in out:
            data[f'{sname}_{v}_td_{k}'] = out[k][keep][::E.KEEP]
        data[f'{sname}_{v}_eps_wc'] = 1 + c_
        data[f'{sname}_{v}_eps_wr_twoline'] = cf.eps_fano2([a], p)[0]
        m[v] = dict(fd=fd, n_above=nab, td_at=tr, td=read(tt, out, tr),
                    min_im_eps_real=float(cf.eps_fano2(a * np.linspace(0.01, 5, 8001), p).imag.min()))
        print(f'{sname} {v}: n above {nab}; ideal w_c R_L,R_R,T = ' + ', '.join(f'{x:.3g}' for x in fd['wc'])
              + '; w_r ' + ', '.join(f'{x:.3g}' for x in fd['wr']) + f'; two-line time domain at t={tr:g}: '
              + ', '.join(f'{x:.4g}' for x in m[v]['td']), flush=True)
    # real-frequency drive, eps'' removed: a plain lossless dielectric (non-dispersive staircase)
    c_ = chi.real + 0j
    tt, out = td(lambda w: {k: v for k, v in cf.rt(np.broadcast_to(1 + c_, (w.size, c_.size)), d, w).items()
                            if k in ('rL', 'rR', 'tauL')}, a + 0j, 0.0, t_stop=1500.0)
    for k in out:
        data[f'{sname}_real_wr_td_{k}'] = out[k][keep][::E.KEEP]
    m['real_wr_td'] = read(tt, out, 150.0)
    print(f'{sname} real-only at w_r, time domain at t=150: ' + ', '.join(f'{x:.4g}' for x in m['real_wr_td']), flush=True)


def slab_resp(eps_fn, p, L):
    """Homogeneous slab: closed-form t (exp_slab_poles.t_of, stable far below the axis) for tau, and
    r from the TMM (r is only read near the drive line)."""
    nm = {cf.eps_lorentz: 'lorentz', cf.eps_fano2: 'fano2'}[eps_fn]
    return lambda w: {'tauL': S.t_of(nm, p, L, w) * np.exp(-1j * w * L)}


def _cross(x, f):
    """x at the first sign change of f (linear interpolation); None if f keeps its sign."""
    i = np.flatnonzero(np.sign(f[1:]) != np.sign(f[:-1]))
    if not i.size:
        return None
    i = i[0]
    return float(x[i] - f[i] * (x[i + 1] - x[i]) / (f[i + 1] - f[i]))


def section_b(data, meta):
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag); L = 1.0
    m = meta.setdefault('b', {})
    # (i) fixed w0^2, wp^2 of the B3a gain slab; gamma swept
    p0 = cf.lorentz_design_gamma(np.array([-0.3j]), wc, b)          # gamma/2|w''| = 0.5
    G = np.round(np.linspace(0.25, 2.5, 46), 4)
    sx, sy = np.linspace(0.85, 1.15, 301), np.linspace(-0.15, 0.02, 341)
    rows = []
    for g in G:
        p = dict(wp2=p0['wp2'], w02=p0['w02'], gam=np.array([g * 2 * b]))
        eps_c = cf.eps_lorentz([wc], p)[0, 0]
        Tc = abs(cf.rt(cf.eps_lorentz([wc], p), np.array([L]), [wc])['tauL'][0]) ** 2
        top = S.top_pole('lorentz', p, L, sx, sy, a)
        tt, out = td(slab_resp(cf.eps_lorentz, p, L), wc, 0.0)
        Tt = float(out['tauL'][np.searchsorted(tt, T_READ_UNSTABLE)] ** 2)
        rows.append([g, eps_c.real, eps_c.imag, Tc, Tt, top.real, top.imag])
        if g in (0.5, 0.9, 1.1, 1.5):
            keep = (tt >= 0) & (tt <= 100)
            data['b_i_t'] = tt[keep][::E.KEEP]; data[f'b_i_T_g{g:g}'] = out['tauL'][keep][::E.KEEP] ** 2
    data['b_i'] = np.array(rows)
    R = data['b_i']
    m['i'] = dict(w02=float(p0['w02'][0]), wp2=float(p0['wp2'][0]), L=L, t_read=T_READ_UNSTABLE,
                  gamma_where_top_pole_crosses=_cross(R[:, 0], R[:, 6] + ETA),
                  im_eps_sign_change_at=_cross(R[:, 0], R[:, 2]))
    print(f'b(i): Im eps(w_c) changes sign at gamma/2|w"| = {m["i"]["im_eps_sign_change_at"]}; slab top pole '
          f'crosses the drive line at {m["i"]["gamma_where_top_pole_crosses"]}', flush=True)
    for g in (0.3, 0.5, 0.9, 0.99, 1.01, 1.1, 1.5, 2.0):
        j = np.argmin(np.abs(R[:, 0] - g))
        print(f'   gamma/2|w"|={R[j,0]:.3g}: eps(w_c)={R[j,1]:.3f}{R[j,2]:+.3f}i  T(w_c)={R[j,3]:.4g}  '
              f'T(t={T_READ_UNSTABLE:g})={R[j,4]:.4g}  top pole {R[j,5]:.4f}{R[j,6]:+.4f}i', flush=True)
    # (ii)/(iii) carrier sweep along the drive line
    X_ = np.round(np.linspace(0.9, 1.1, 41), 4)
    media = {'lor_gain': cf.lorentz_design_gamma(np.array([-0.3j]), wc, b),
             'lor_loss': cf.lorentz_design_gamma(np.array([0.3j]), wc, 3 * b),
             'fano2': E.designs(np.array([E.EPS_SLAB - 1]), wc)['fano2']}
    xf = np.linspace(0.9, 1.1, 801); data['b_xf'] = xf
    for nm, p in media.items():
        fn = cf.eps_lorentz if nm.startswith('lor') else cf.eps_fano2
        key = 'lorentz' if nm.startswith('lor') else 'fano2'
        wl = xf * a - 1j * b
        data[f'b_fd_{nm}'] = np.abs(S.t_of(key, p, L, wl) * np.exp(-1j * wl * L)) ** 2
        top = S.top_pole(key, p, L, sx, sy, a)
        stable = top.imag < -ETA
        c = 0.9 * b if stable else 0.0
        tr = T_READ_STABLE if stable else T_READ_UNSTABLE
        rows = []
        for x in X_:
            tt, out = td(slab_resp(fn, p, L), x * a - 1j * b, c)
            rows.append([x, float(out['tauL'][np.searchsorted(tt, tr)] ** 2)])
        data[f'b_td_{nm}'] = np.array(rows)
        fdx = np.interp(X_, xf, data[f'b_fd_{nm}'])
        m[nm] = dict(top_pole=[top.real, top.imag], stable=bool(stable), t_read=tr,
                     max_rel_dev=float(np.max(np.abs(np.array(rows)[:, 1] / fdx - 1))))
        print(f'b carrier sweep {nm}: top pole {top:.4f}, read at t={tr:g}; max |T_td/T_fd - 1| = {m[nm]["max_rel_dev"]:.3g}',
              flush=True)


def section_e(data, meta):
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag)
    chi, d, media = X.structure('b8')
    x = np.linspace(0.8, 1.2, 801); data['e_x'] = x
    m = meta.setdefault('e', {})
    for nm, p in media.items():
        for lab, w in (('drive', x * a - 1j * b), ('real', x * a + 0j)):
            o = cf.rt_model(E.MODELS[nm], p, d, w)
            data[f'e_{nm}_{lab}_AL'] = 1 - np.abs(o['rL']) ** 2 - np.abs(o['tauL']) ** 2
            data[f'e_{nm}_{lab}_AR'] = 1 - np.abs(o['rR']) ** 2 - np.abs(o['tauL']) ** 2
        AL = data[f'e_{nm}_drive_AL']; neg = x[AL < 0]
        m[nm] = dict(A_L_at_wc=float(np.interp(1, x, AL)), A_R_at_wc=float(np.interp(1, x, data[f'e_{nm}_drive_AR'])),
                     A_L_negative_band=[float(neg.min()), float(neg.max())] if neg.size else None,
                     min_A_real=float(min(data[f'e_{nm}_real_AL'].min(), data[f'e_{nm}_real_AR'].min())))
        print(f'e {nm}: on the drive line A_L(w_c)={m[nm]["A_L_at_wc"]:.4g} A_R(w_c)={m[nm]["A_R_at_wc"]:.4g}; '
              f'A_L < 0 for Re w/w_r in {m[nm]["A_L_negative_band"]}; min A on the real axis {m[nm]["min_A_real"]:.3g}',
              flush=True)


def section_k(data, meta):
    wc = cf.omega_c(ETA); a = wc.real
    y, chi, d = cf.discretize(E.simple_target, -E.SIMPLE['Y'], E.SIMPLE['Y'], E.SIMPLE['N'])
    D = E.designs(chi, wc)
    data['k_y'] = y
    data['k_eps_wr_lorentz'] = cf.eps_lorentz([a], D['lorentz'])[0]
    data['k_eps_wr_fano2'] = cf.eps_fano2([a], D['fano2'])[0]
    meta['k'] = {nm: dict(min_re=float(data[f'k_eps_wr_{nm}'].real.min()), max_re=float(data[f'k_eps_wr_{nm}'].real.max()),
                          max_im=float(data[f'k_eps_wr_{nm}'].imag.max()), min_im=float(data[f'k_eps_wr_{nm}'].imag.min()))
                 for nm in ('lorentz', 'fano2')}
    print('k:', meta['k'], flush=True)


def section_contrast(data, meta):
    wc = cf.omega_c(ETA); a, b = wc.real, abs(wc.imag)
    CM = np.round(np.arange(0.1, 1.01, 0.1), 3)
    rows = []
    for cm in CM:
        s = dict(E.SIMPLE, chimax=cm)
        tgt = lambda y: s['chimax'] * s['delta'] ** 4 / (y + 1j * s['delta']) ** 4 * cf.cos2_window(y, s['Y'])
        y, chi, d = cf.discretize(tgt, -s['Y'], s['Y'], s['N'])
        row = [cm]
        for v in ('target', 'loss'):
            c_ = variant(chi, v)
            o = cf.rt(1 + c_, d, [wc])
            p = cf.fano2_design(c_, wc)
            nab = X.count_above(cf.eps_fano2, p, d, 0.0, 's', ETA)
            c = 0.9 * b if nab == 0 else 0.0
            tt, out = td(stack_resp(cf.eps_fano2, p, d), wc, c)
            tr = T_READ_STABLE if c > 0 else T_READ_UNSTABLE
            row += [abs(o['rL'][0]) ** 2, abs(o['rR'][0]) ** 2, abs(o['tauL'][0]) ** 2] + read(tt, out, tr) + [nab]
        rows.append(row)
        print(f'contrast chi_max={cm:.1f}: target ideal T={row[3]:.4f} R_L={row[1]:.2e} td T={row[6]:.4f} R_L={row[4]:.2e} '
              f'(n above {row[7]:g}); all-loss ideal T={row[10]:.4f} R_L={row[8]:.2e} td T={row[13]:.4f} (n above {row[14]:g})',
              flush=True)
    data['contrast'] = np.array(rows)
    meta['contrast'] = dict(columns=['chimax'] + [f'{v}_{q}' for v in ('target', 'loss') for q in
                                                  ('RL', 'RR', 'T', 'td_RL', 'td_RR', 'td_T', 'n_above')])


if __name__ == '__main__':
    which = sys.argv[1:] or ['a', 'l', 'b', 'e', 'k', 'contrast']
    fn = os.path.join(_HERE, 'data', 'advisor_items.npz')
    data, meta = {}, {}
    if os.path.exists(fn):
        Q = np.load(fn); data = {k: Q[k] for k in Q.files if k != 'meta'}; meta = json.loads(str(Q['meta']))
    try:
        meta['git'] = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=_HERE, text=True).strip()
    except Exception:
        meta['git'] = 'n/a'
    meta.update(eta=ETA, t_read_stable=T_READ_STABLE, t_read_unstable=T_READ_UNSTABLE)
    for s in which:
        t0 = time.time()
        {'a': lambda: section_profiles('b8', data, meta), 'l': lambda: section_profiles('b10', data, meta),
         'b': lambda: section_b(data, meta), 'e': lambda: section_e(data, meta), 'k': lambda: section_k(data, meta),
         'contrast': lambda: section_contrast(data, meta)}[s]()
        print(f'[{s}: {time.time() - t0:.0f} s]', flush=True)
        np.savez(fn, meta=json.dumps(meta, default=float), **data)
    print('saved data/advisor_items.npz')
