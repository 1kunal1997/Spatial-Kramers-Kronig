"""FP-pole chains of the B7 slabs (eps(w_c) = 1 - 0.3i, eta = 0.05) against the near-pole formulas
(FINDINGS.md, "Fabry-Perot poles of a dispersive slab", 2026-12-10).

For each material pole w_p (one per Lorentz term) the exact FP poles are tracked from large m
down, solving n(w) w L - i ln r(w) = m pi with m continuous (thin line) and marking integer m
(open circles). Overlays: straight-ray formula w_p - A (w_p L / m pi)^2 (yellow dotted) and circle
formula w_p - A / ((m pi / (w_p L))^2 - eps_reg) (white dashed), A = f/(2 Omega), eps_reg = eps(w_p)
minus the singular term. Background maps are the stored log10|t| maps of data/slab_poles.npz.
Prints the error table used in FINDINGS.
Run: python theory/cfreq_skk/fig_fp_chains.py   -> figures/chains_overlay.png
"""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
import sys; sys.path.insert(0,'.')
import numpy as np, cfreq_lib as cf, exp_stable_gain as E, json
from scipy.optimize import newton
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W=2*np.pi; wc=cf.omega_c(0.05); D=E.designs(np.array([-0.3j]),wc)
P=np.load('data/slab_poles.npz',allow_pickle=True)
def lines(name):
    p=D[name]
    if name=='lorentz': return p,[('Lorentz',p['wp2'][0],p['w02'][0],p['gam'][0])]
    return p,[('broad',p['f1'][0],p['w0'][0]**2,p['g1']),('narrow',-p['f2'][0],p['w0'][0]**2,p['g2'])]
def track(name,L,f,w02,g,p):
    epsf=lambda w:E.MODELS[name]([w],p)[0,0]
    Om=np.sqrt(w02-g**2/4); wp=Om-1j*g/2; A=f/(2*Om)
    ereg=epsf(wp+1e-7)+A/1e-7
    def F(w,m):
        n=np.sqrt(epsf(w)); na=np.sqrt(A/(wp-w)+ereg)
        n=n if (n*np.conj(na)).real>0 else -n
        return n*w*L-1j*np.log((n-1)/(n+1))-m*np.pi
    ms=np.round(np.arange(60*L,0.49,-0.05),2); prev=None; path=[]; ints=[]
    for m in ms:
        g0=wp-A*(wp*L/(m*np.pi))**2 if prev is None else prev
        try:
            w=newton(lambda w:F(w,m),g0,tol=1e-12,maxiter=100)
        except Exception: break
        if abs(F(w,m))>1e-7*max(m,1) or (prev is not None and abs(w-prev)>0.02*W): break
        prev=w; path.append(w)
        if abs(m-round(m))<1e-9: ints.append((int(round(m)),w))
    mm=np.linspace(0.5,300,20000)
    circ=wp-A/((mm*np.pi/(wp*L))**2-ereg); ray=wp-A*(wp*L/(mm*np.pi))**2
    return dict(wp=wp,A=A,ereg=ereg,path=np.array(path),ints=ints,circ=circ,ray=ray,mstop=m)
cases=[('lorentz',1.0,'tallmap_t_lorentz','single Lorentz (Long), L = 1λ'),
       ('fano2',1.0,'map_fano2_L1','two-line, L = 1λ'),('fano2',5.0,'map_fano2_L5','two-line, L = 5λ')]
fig,axs=plt.subplots(1,3,figsize=(15,4.6))
res={}
for ax,(name,L,key,ttl) in zip(axs,cases):
    x,y=P['tall_x'],P['tall_y']
    ax.pcolormesh(x,y,np.clip(P[key],-1,3),cmap='magma',shading='auto',vmin=-1,vmax=3)
    ax.axhline(-0.05,color='w',ls='--',lw=0.8); ax.plot(1,-0.05,'c*',ms=9)
    p,ls=lines(name)
    for (lab,f,w02,g),col in zip(ls,('cyan','lime')):
        r=track(name,L,f,w02,g,p); res[(name,L,lab)]=r
        z=r['path']/W; ax.plot(z.real,z.imag,'-',color=col,lw=0.6,alpha=0.6)
        zi=np.array([w for m,w in r['ints']])/W; ax.plot(zi.real,zi.imag,'o',mfc='none',mec=col,ms=4)
        c=r['circ']/W; ax.plot(c.real,c.imag,'--',color='w',lw=0.9)
        q=r['ray']/W; ax.plot(q.real,q.imag,':',color='yellow',lw=1.2)
        ax.plot(r['wp'].real/W,r['wp'].imag/W,'wx',ms=8,mew=2)
        print(f"{ttl} {lab}: ω_p/ω_r={r['wp']/W:.4f} A={r['A']:+.4f} ε_reg={r['ereg']:.3f} tracked to m={r['mstop']}; "
              f"integer poles in window: {[ (m,round((w/W).real,4),round((w/W).imag,4)) for m,w in r['ints'] if m<=25 and 0.85<(w/W).real<1.15 and (w/W).imag>-0.3]}")
    ax.set_xlim(0.85,1.15); ax.set_ylim(-0.30,0.005); ax.set_title(ttl); ax.set_xlabel('Re ω/ω_r'); ax.set_ylabel('Im ω/ω_r')
fig.tight_layout(); fig.savefig(os.path.join(_HERE,'figures','chains_overlay.png'),dpi=130)

print('\nTABLE')
for key in [('lorentz',1.0,'Lorentz'),('fano2',1.0,'broad'),('fano2',1.0,'narrow'),('fano2',5.0,'narrow')]:
    r=res[key]; wp,A,ereg=r['wp'],r['A'],r['ereg']; L=key[1]
    d=dict(r['ints'])
    for m in (5,10,20,40):
        if m not in d: continue
        w=d[m]; ray=wp-A*(wp*L/(m*np.pi))**2; circ=wp-A/((m*np.pi/(wp*L))**2-ereg)
        e1=abs(ray-w)/abs(w-wp); e2=abs(circ-w)/abs(w-wp)
        print(f'{key} m={m:2d} exact={w/W:.4f} ray={ray/W:.4f} ({100*e1:.1f}%) circle={circ/W:.4f} ({100*e2:.1f}%)')
    dd=abs((ereg*wp**2).imag)/abs(wp)**2
    print(f'   circle diameter |A| |w_p|^2/|Im(eps_reg w_p^2)| = {abs(A)/dd/W:.3f} w_r')
