"""Oblique incidence in the TIME domain for the two-line sKK stacks (2026-12-11, pre-draft TODO "must").

Question: does the all-angle property of the sKK profile survive in the time domain? B9 only had EIT
layers and 3 angles. Here, at each angle 0-80 deg (s and p):
  1. pole check: the number of poles of t, r_L, r_R (zeros of the transfer-matrix denominator A - B)
     with Im w > -|w''| (above the drive line), by the argument principle on a contour in
     Re w/w_r in [0.05, 4], Im w/w_r in [-eta, +0.05]. 0 <=> the w_c steady state is reached AND
     the shifted-contour synthesis at -0.9|b| is exact;
  2. time domain: R_L(t), R_R(t), T(t) = |out(t)/E_inc(t)|^2 (r centre-referenced, T relative to free
     propagation; cfreq_lib.rt), read at t = 150 T_r, against the frequency-domain values at w_c.
The pulse arrives from a fixed direction: kx = w sin(theta) at every (complex) frequency (cf.rt).
Media: two-line layers (cfreq_lib.fano2_design, f2/f1 = 0.40) and, for contrast, single-Lorentz
(Long-type) layers (lorentz_design, kappa = 0.5 kappa_max, as exp_stable_gain.designs). Single
Lorentz: unshifted synthesis (its poles lie above w_c), so it is read at t = 85 (drive > 1e-12).
Structures:
  'b8'  : B8's 4th-order-pole unit-transmission target, eta = 0.05 (exp_stable_gain.SIMPLE);
  'b10' : B10's Longhi bidirectional target, Theta = 3 k0 (exp_longhi_bidir.LONGHI), two-line only.
Writes data/oblique_td.npz (+ meta JSON). Figure: fig_stable_gain.py oblique (B11_oblique_td.png).
  python theory/cfreq_skk/exp_oblique_td.py [b8] [b10]      (~10 min for both)
"""
import sys, os, json, time, subprocess, warnings
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np
import cfreq_lib as cf
import exp_stable_gain as E
import exp_longhi_bidir as LB

warnings.filterwarnings('ignore', category=RuntimeWarning)   # ratios divide by the (zero) drive before t0
ETA = 0.05
ANGLES = np.arange(0, 81, 10.0)
ANGLES_FD = np.arange(0, 85.5, 0.5)                          # frequency-domain curves
T_READ, T_READ_LOR = 150.0, 85.0
TRACE_ANGLES = (0.0, 40.0, 80.0)                             # full time traces kept for these (s and p)


def denom(eps_fn, p, d, w, theta, pol, chunk=4096):
    """A - B of cfreq_lib._rt_from_M: its zeros are the poles of r_L, t_L (and, by reciprocity of
    the determinant, of r_R, t_R). Analytic wherever eps is (no material pole in our strip)."""
    w = np.atleast_1d(np.asarray(w, complex))
    out = np.empty(w.size, complex)
    for i in range(0, w.size, chunk):
        ws = w[i:i + chunk]
        kx = ws * np.sin(np.radians(theta)); kb = np.sqrt(ws ** 2 - kx ** 2)
        kb = np.where(kb.real < 0, -kb, kb)
        m11, m12, m21, m22 = cf._layer_product(eps_fn(ws, p), np.asarray(d, float), ws, kx, None, pol)
        A = 1j * kb * m11 - m21; B = -kb ** 2 * m12 - 1j * kb * m22
        out[i:i + chunk] = (A - B) * np.exp(1j * kb * d.sum())    # remove the vacuum e^{-ikL} winding
    return out


def count_above(eps_fn, p, d, theta, pol, eta, x=(0.05, 4.0), top=0.05, n=60000):
    """Argument principle: zeros of A - B inside Re w/a in x, -eta < Im w/a < top (counterclockwise)."""
    a = cf.TWO_PI; x0, x1 = x
    z = np.concatenate([np.linspace(x0, x1, n) - 1j * eta, x1 + 1j * np.linspace(-eta, top, n // 10),
                        np.linspace(x1, x0, n) + 1j * top, x0 + 1j * np.linspace(top, -eta, n // 10)]) * a
    ph = np.unwrap(np.angle(denom(eps_fn, p, d, z, theta, pol)))
    return float(np.round((ph[-1] - ph[0]) / (2 * np.pi), 3))


def td_all(eps_fn, p, d, eta, c, theta, pol):
    """|r_L|, |r_R|, |tau_L| (output / drive) vs time, one TMM pass (as exp_longhi_bidir.td_all)."""
    L = d.sum(); t = np.arange(E.NT) * E.DT
    w = cf.rfft_omega(E.NT, E.DT) - 1j * c
    R = cf.rt_model(eps_fn, p, d, w, theta=theta, pol=pol)
    out = {}
    for key, resp in (('rL', R['rL']), ('rR', R['rR']), ('tauL', R['tauL'])):
        dcx, o = cf.complex_response_shifted(lambda _w, r=resp: r, t, eta, E.T_ON, E.T0, c)
        out[key] = np.abs(o / dcx)
    return t - E.T0, out


def structure(name):
    wc = cf.omega_c(ETA)
    if name == 'b8':
        y, chi, d = cf.discretize(E.simple_target, -E.SIMPLE['Y'], E.SIMPLE['Y'], E.SIMPLE['N'])
        D = E.designs(chi, wc)
        return chi, d, {'fano2': D['fano2'], 'lorentz': D['lorentz']}
    s = LB.LONGHI
    x, chi, d = cf.discretize(LB.longhi_target(**s), -s['Y'], s['Y'], s['N'])
    return chi, d, {'fano2': cf.fano2_design(chi, wc)}


if __name__ == '__main__':
    which = sys.argv[1:] or ['b8', 'b10']
    fn = os.path.join(_HERE, 'data', 'oblique_td.npz')
    data, meta = {}, {}
    if os.path.exists(fn):                         # keep the other structure's results
        Q = np.load(fn); data = {k: Q[k] for k in Q.files if k != 'meta'}; meta = json.loads(str(Q['meta']))
    try:
        meta['git'] = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=_HERE, text=True).strip()
    except Exception:
        meta['git'] = 'n/a'
    meta.update(eta=ETA, angles=ANGLES.tolist(), angles_fd=ANGLES_FD.tolist(), t_read=T_READ,
                t_read_lorentz=T_READ_LOR, trace_angles=list(TRACE_ANGLES))
    wc = cf.omega_c(ETA); b = abs(wc.imag)
    for sname in which:
        t0 = time.time()
        chi, d, media = structure(sname)
        meta[sname] = {}
        for pol in ('s', 'p'):                     # frequency domain at w_c (same for every realisation)
            rows = []
            for th in ANGLES_FD:
                o = cf.rt(1 + chi, d, [wc], theta=th, pol=pol)
                rows.append([abs(o['rL'][0]) ** 2, abs(o['rR'][0]) ** 2, abs(o['tauL'][0]) ** 2])
            data[f'{sname}_fd_{pol}'] = np.array(rows)
        for mname, p in media.items():
            eps_fn = E.MODELS[mname]
            for pol in ('s', 'p'):
                rows, nab = [], []
                for th in ANGLES:
                    n_above = count_above(eps_fn, p, d, th, pol, ETA) if mname == 'fano2' else np.nan
                    c = 0.9 * b if mname == 'fano2' else 0.0
                    if mname == 'fano2' and n_above != 0:
                        c = 0.0                    # a pole above the drive: the shifted contour is invalid
                    tt, r = td_all(eps_fn, p, d, ETA, c, th, pol)
                    tr = T_READ if c > 0 else T_READ_LOR
                    i = np.searchsorted(tt, tr)
                    oc = cf.rt(eps_fn([wc], p), d, [wc], theta=th, pol=pol)
                    pred = [abs(oc['rL'][0]) ** 2, abs(oc['rR'][0]) ** 2, abs(oc['tauL'][0]) ** 2]
                    td = [r['rL'][i] ** 2, r['rR'][i] ** 2, r['tauL'][i] ** 2]
                    rows.append(pred + td); nab.append(n_above)
                    if th in TRACE_ANGLES:
                        keep = (tt >= 0) & (tt <= 160)
                        data[f'{sname}_{mname}_t'] = tt[keep][::E.KEEP]
                        for k in ('rL', 'rR', 'tauL'):
                            data[f'{sname}_{mname}_{pol}{th:g}_{k}'] = r[k][keep][::E.KEEP]
                    print(f'{sname} {mname} {pol} {th:4.0f} deg: poles above drive {n_above}; predicted '
                          f'R_L={pred[0]:.3g} R_R={pred[1]:.3g} T={pred[2]:.6f}; time domain at t={tr:g}: '
                          f'R_L={td[0]:.3g} R_R={td[1]:.3g} T={td[2]:.6f}', flush=True)
                data[f'{sname}_{mname}_{pol}'] = np.array(rows)
                data[f'{sname}_{mname}_{pol}_nabove'] = np.array(nab, float)
                A_ = np.array(rows)
                rel = np.abs(A_[:, 3:] - A_[:, :3]) / np.maximum(A_[:, :3], 1e-30)
                meta[sname][f'{mname}_{pol}'] = dict(
                    max_rel_dev_td_vs_pred=[float(v) for v in rel.max(axis=0)],
                    max_RL_pred=float(A_[:, 0].max()), max_RL_td=float(A_[:, 3].max()),
                    min_T_td=float(A_[:, 5].min()), max_T_td=float(A_[:, 5].max()),
                    n_above=[float(v) for v in nab])
                print(f'  {sname} {mname} {pol}: max relative deviation (time domain vs w_c) R_L, R_R, T = '
                      + ', '.join(f'{v:.2e}' for v in rel.max(axis=0)), flush=True)
        print(f'{sname} done ({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(os.path.join(_HERE, 'data'), exist_ok=True)
    np.savez(fn, meta=json.dumps(meta, default=float), **data)
    print('saved data/oblique_td.npz')
