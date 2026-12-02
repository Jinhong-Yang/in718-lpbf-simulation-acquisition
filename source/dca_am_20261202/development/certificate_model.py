"""Campaign-level discrepancy scoring and acquisition. Input layout: P [W], v [mm/s], D4sigma [um], T [C]."""
import itertools
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/".packages"))
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

N_DRAWS=512
SEED=2026120202
A_REF=.40
DIFFUSIVITY=6.105006105006105e-6
HS=8190.*652.*(1298.+273.15)
DOMAIN_UPPER=30.
COST_PER_S=.1

def eta(x):
    p,v,d,_=np.asarray(x,dtype=float).T
    if np.any(np.minimum(np.minimum(p,v),d)<=0):
        raise ValueError("Nonpositive power, speed or spot")
    return A_REF*p/(HS*np.sqrt(np.pi*DIFFUSIVITY*(v*1e-3)*(d*1e-6/4)**3))

def structure(x):
    p,v,d,_=x.T
    return np.column_stack([np.log((p/v)/(285./960.)),np.log(v/960.),(d-67.)/20.])

def fit_baseline(x,y,w):
    w=np.asarray(w,dtype=float);w=w/w.sum()
    design=np.column_stack([np.ones(len(x)),np.log(eta(x))])
    coef=np.linalg.lstsq(design*np.sqrt(w[:,None]),np.log(y/x[:,2])*np.sqrt(w),rcond=None)[0]
    raw=x[:,2]*np.exp(design@coef)
    mu=float(w@(y-raw));z=structure(x);center=w@z;z-=center
    beta=np.linalg.solve(z.T@(w[:,None]*z)+.05*np.eye(z.shape[1]),z.T@(w*(y-raw-mu)))
    return coef,mu,center,beta

def baseline(x,params):
    coef,mu,center,beta=params
    a=x[:,2]*np.exp(coef[0]+coef[1]*np.log(eta(x)))
    return a,np.maximum(np.finfo(float).eps,a+mu+(structure(x)-center)@beta)

def gp_features(x):
    p,v,d,t=x.T
    return np.column_stack([np.log(p/285.)/.35,np.log(v/960.)/.45,(t-23.5)/100.,(d-67.)/20.])

def matern(x,y,length):
    r=np.sqrt(3.)*cdist(gp_features(x),gp_features(y))/length
    return (1+r)*np.exp(-r)

def gp(xf,rf,x,length=1.):
    mean=float(np.mean(rf))
    # Lower limit on scale reflects the fixed 5% nominal discrepancy scale only in the decision,
    # the covariance comes from F simulation residuals.
    amp=max(float(np.std(rf)),np.finfo(float).eps**.25)
    k=matern(xf,xf,length)+1e-5*np.eye(len(xf))
    cross=matern(x,xf,length)
    mu=mean+cross@np.linalg.solve(k,rf-mean)
    var=amp**2*(matern(x,x,length)-cross@np.linalg.solve(k,cross.T))
    return mu,(var+var.T)/2

def condition(mu,cov,sites,responses):
    s=np.asarray(sites,dtype=int)
    if not len(s):
        return np.zeros_like(mu)
    nugget=max(1e-10,float(np.max(np.diag(cov)))*1e-9)
    cross=np.linalg.solve(cov[np.ix_(s,s)]+nugget*np.eye(len(s)),cov[s,:])
    return mu+(np.asarray(responses)-mu[s])@cross

def campaign_bound(delta,klo,t,B,E,scale,w):
    # All campaign offsets share one beta. Breakpoints outside the interval project to endpoints.
    vals=np.atleast_2d(delta)
    if t<=0 or klo<=0:
        return np.full(len(vals),-2*E)
    scale=np.asarray(scale);w=np.asarray(w)
    offsets=np.column_stack([np.full(len(vals),-B),np.full(len(vals),B),-klo*vals/scale,(t-klo)*vals/scale])
    offsets=np.clip(offsets,-B,B)
    mid=klo*vals[:,None,:]+offsets[:,:,None]*scale
    gain=(np.abs(mid)-np.abs(mid-t*vals[:,None,:]))@w
    return np.min(gain,axis=1)-2*E

def best_certificate(delta,klo,khat,q,base,w,extra_e=0.):
    w=np.asarray(w);avg=float(w@base);s=base/avg;sigma=.05*avg
    if klo<=0 or khat<=0 or not np.any(delta):
        return 0.,0.,False
    grid=np.array([klo,.5*(klo+khat),khat])
    lbs=np.array([campaign_bound(delta,klo,t,q*sigma,q*sigma+extra_e,s,w)[0] for t in grid])
    j=int(np.argmax(lbs))
    return float(grid[j]),float(lbs[j]),bool(lbs[j]>0)

def choose(mu_list,cov_list,base,price,*,seed=SEED,active=None,weights=None):
    # q0=k0=1. Common random numbers for every candidate set and true (unseen) responses.
    n=len(base)
    active=np.ones(n,dtype=bool) if active is None else np.asarray(active,dtype=bool)
    if not active.any():
        return (),0.
    b=base[active];w=np.full(len(b),1./len(b)) if weights is None else np.asarray(weights)
    avg=float(w@b);sigma=.05*avg;scale=b/avg
    draws=[]
    for mu,cov in zip(mu_list,cov_list):
        eig,axes=np.linalg.eigh(cov)
        innovations=np.random.default_rng(seed).standard_normal((N_DRAWS,n))
        draws.append(mu+innovations@(axes*np.sqrt(np.maximum(eig,0))).T)
    # Expected values are evaluated before buying, using a deterministic design and 512 draws.
    cache={():0.}
    def val(sites):
        sites=tuple(sorted(sites))
        if sites not in cache:
            lower=[]
            for mu,cov,sims in zip(mu_list,cov_list,draws):
                d=condition(mu,cov,sites,sims[:,list(sites)])[:,active]
                lb=campaign_bound(d,1.,1.,sigma,sigma,scale,w)
                lower.append(float(np.maximum(lb,0).mean()))
            cache[sites]=min(lower)-len(mu_list)*price*len(sites)
        return cache[sites]
    allowed=np.flatnonzero(active).tolist()
    if len(allowed)<2:
        return (),0.
    def pick(options):
        return min(options,key=lambda ids:(-val(ids),ids))
    current=pick(itertools.combinations(allowed,2))
    candidates=[(),current]
    for nsites in range(3,min(8,len(allowed))+1):
        current=pick([tuple(sorted((*current,i))) for i in allowed if i not in current])
        if nsites in (4,8):candidates.append(current)
    winner=pick(candidates)
    return winner,float(val(winner))

def slope(delta,residual,w):
    take=abs(delta)>1.e-10
    if not take.any():
        return None
    r=np.asarray(residual)[take]/delta[take]
    ww=np.asarray(w)[take]*abs(delta[take])
    idx=np.argsort(r,kind="stable")
    return float(r[idx[np.searchsorted(np.cumsum(ww[idx]),.5*ww.sum())]])

def fit_kappa(blocks):
    # Exact finite two-campaign bootstrap distribution, with replacement and equal campaign weight.
    n=len(blocks)
    def combine(sequence):
        d,r,w=zip(*(blocks[i] for i in sequence))
        return slope(np.concatenate(d),np.concatenate(r),np.concatenate([a/a.sum()/len(w) for a in w]))
    separate=[combine([i]) for i in range(n)]
    khat=combine(list(range(n)))
    if khat is None or any(v is None for v in separate):
        return {"khat":khat,"campaign_slopes":separate,"se":None,"klo":0.,"identified":False}
    boots=np.array([combine(ix) for ix in itertools.product(range(n),repeat=n)],dtype=float)
    se=float(boots.std(ddof=0))
    return {"khat":float(khat),"campaign_slopes":separate,"se":se,
            "klo":max(0.,min(min(separate)-.1,khat-2*se)),"identified":True}

def score_event(y,base,delta,klo,scale,w,sigma_o,sigma_e):
    # Continuous epigraph LP in (kappa, beta, q, absolute residuals); used only after public deposit on K.
    y=np.asarray(y);n=len(y)
    if n==0 or sigma_o<=0 or sigma_e<=0:raise ValueError("Empty campaign or invalid scale")
    mat=np.zeros((2*n+3,3+n));rhs=np.zeros(2*n+3);eye=np.eye(n)
    mat[:n,0]=-delta;mat[:n,1]=-scale;mat[:n,3:]=-eye;rhs[:n]=base-y
    mat[n:2*n,0]=delta;mat[n:2*n,1]=scale;mat[n:2*n,3:]=-eye;rhs[n:2*n]=y-base
    mat[-3,1]=1.;mat[-2,1]=-1.;mat[-3:-1,2]=-sigma_o
    mat[-1,2]=-sigma_e;mat[-1,3:]=w
    objective=np.r_[0.,0.,1.,np.zeros(n)]
    result=linprog(objective,A_ub=mat,b_ub=rhs,bounds=[(klo,None),(None,None),(0,None)]+[(0,None)]*n,method="highs")
    if not result.success:raise RuntimeError(result.message)
    k,b,q=result.x[:3]
    actual=max(abs(b)/sigma_o,np.asarray(w)@abs(y-base-k*delta-scale*b)/sigma_e)
    if not np.isclose(q,actual,atol=1e-7,rtol=1e-7):raise ArithmeticError("LP witness check failed")
    return float(q),float(k),float(b)

def anchor_indices(conditions,strata,inputs,active):
    out={}
    for s in sorted(set(strata[active])):
        ids=np.flatnonzero(active&(strata==s))
        energy=inputs[ids,0]/inputs[ids,1];middle=np.median(energy)
        out[str(s)]=int(min(zip(abs(energy-middle),conditions[ids],ids))[-1])
    return out

def centered_anchors(base,delta,strata,anchors,y_anchor,w):
    scale=base/np.average(base,weights=w)
    b=base.copy();d=delta.copy()
    for label,i in anchors.items():
        ids=strata==label
        b[ids]+=scale[ids]*(y_anchor[label]-base[i])/scale[i]
        d[ids]-=scale[ids]*delta[i]/scale[i]
    return b,d
