"""Development-only discrepancy GP and expected absolute-risk design at a shared cache."""
import numpy as np

from prepare_development import interpolation


def matern(a, b, scale):
    r = np.sqrt(3) * np.linalg.norm(a[:,None]-b,axis=-1) / scale
    return (1 + r)*np.exp(-r)


def absolute_normal(center, sd):
    # E|Normal(center, sd^2)|. The CDF polynomial has absolute error below 8e-8.
    s = np.maximum(sd, 1e-7)
    a = np.abs(center)
    z = a/s
    t = 1/(1+.2316419*z)
    density = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    tail = density*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
    return 2*s*density+a*(1-2*tail)


def measurements(q, site_prior):
    delta = (q.astype(float)-site_prior).reshape(*q.shape[:-1],3,45).mean(-1)
    return delta.reshape(len(q),54)


def frozen_fit(d):
    train = d["train_discrepancy"].astype(float).mean(1)
    cal = d["cal_discrepancy"].astype(float).mean(1)
    xd,xc=d["train_xy"],d["cal_xy"]
    target = train.mean(0)
    validation=[]
    for scale in (.14,.26,.42,.65,.9):
        for ridge in (.005,.025,.1):
            matrix = matern(xd,xd,scale) + ridge*np.eye(len(xd))
            w = np.linalg.solve(matrix,matern(xd,xc,scale)).T
            y = np.einsum("ci,lis->lcs",w,target)
            score = float(np.abs(cal-y).mean())
            validation.append((score,scale,ridge))
    _,scale,ridge=min(validation)
    train_q = measurements(d["train_q"],d["site_prior"])
    cal_q = measurements(d["cal_q"],d["site_prior"])
    qm = train_q.mean(0)
    dv = train_q-qm
    empirical=dv.T@dv/(len(train_q)-1)
    # Optical histories and station channels have their own measured marginal scales.
    sig=np.sqrt(np.maximum(np.diag(empirical),.25))
    design=matern(d["sites"],d["sites"],scale)
    histcorr=np.array([[1,.65],[.65,1]])
    stationcorr=np.full((3,3),.6)+np.eye(3)*.4
    spatial=np.kron(np.kron(histcorr,design),stationcorr)*sig[:,None]*sig
    K=.8*empirical+.2*spatial+.01*np.eye(54)
    inv=np.linalg.inv(matern(xd,xd,scale)+ridge*np.eye(len(xd)))
    def evaluated(x):
        w=matern(x,xd,scale)@inv
        ensemble=np.einsum("ci,wlij->wlcj",w,train,optimize=True)
        ym=ensemble.mean(0)
        dev=ensemble-ym
        cross=.8*np.einsum("wlcs,wn->lcsn",dev,dv,optimize=True)/(len(train_q)-1)
        var=np.maximum(np.square(dev).sum(0)/(len(train_q)-1),.25)
        return ym,cross,var
    yc,cc,vc=evaluated(xc)
    # Reserve a geometry-dependent error floor from the 16 calibration programs.
    cal_error=(cal-yc)
    floor=np.maximum(.25,np.mean(cal_error**2,axis=(0,2))-vc.mean(1))
    ynew,cnew,vnew=evaluated(d["new_xy"])
    return dict(qmean=qm,qcov=K,ymean=ynew,ycross=cnew,yvar=vnew+floor[:,None,:],
                cal_ymean=yc,cal_cross=cc,cal_var=vc+floor[:,None,:],cal_qraw=cal_q,
                hyper=np.array([scale,ridge]),validation=np.asarray(validation),noise_floor=floor)


def site_indices(ids):
    ids=list(ids)
    return np.arange(54).reshape(2,9,3)[:,ids].transpose(1,0,2).ravel()


class Design:
    def __init__(self,model,sites,x,case,calibration=False):
        prefix="cal_" if calibration else ""
        self.m=model["qmean"]
        self.k=model["qcov"]
        self.x=x
        self.sites=sites
        self.y=model[prefix+"ymean"][:,case]
        self.cross=model["cal_cross" if calibration else "ycross"][:,case]
        self.var=model["cal_var" if calibration else "yvar"][:,case]
        self.empty=np.zeros((len(case),135))

    def condition(self,ids,values):
        idx=site_indices(ids)
        if not len(idx):
            return self.y,np.sqrt(self.var)
        ky=self.cross[...,idx]
        alpha=np.linalg.solve(self.k[np.ix_(idx,idx)],ky.reshape(-1,len(idx)).T).T.reshape(ky.shape)
        mu=self.y+np.einsum("lcsn,n->lcs",alpha,values.ravel()-self.m[idx])
        sd=np.sqrt(np.maximum(self.var-np.sum(ky*alpha,axis=-1),1.e-6))
        return mu,sd

    def corrected(self,ids,values):
        if not len(ids):
            return self.empty
        w=interpolation(self.x,self.sites,ids)
        # One response per optical history, one correction per registered station.
        v=.5*np.einsum("ci,ihs->cs",w,values)/2
        return np.repeat(v,45,axis=-1)

    def apply(self,ids,values):
        mu,sd=self.condition(ids,values)
        change=self.corrected(ids,values)
        raw=absolute_normal(mu,sd)
        shifted=absolute_normal(mu-change,sd)
        benefit=(raw-shifted).mean((0,2))
        use=benefit>.25
        return change*use[:,None],use,benefit

    def scores(self,ids,values,draws,prices,rate):
        # Conditional fantasies share random numbers across all candidate rankings.
        oi=site_indices(ids)
        mu,sd=self.condition(ids,values)
        current=self.apply(ids,values)[0]
        base_by_law=absolute_normal(mu-current,sd).mean((1,2))
        out=np.full((2,9),-np.inf)
        if len(oi):
            old_k=np.linalg.solve(self.k[np.ix_(oi,oi)],self.k[oi])
            old_delta=np.linalg.solve(self.k[np.ix_(oi,oi)],values.ravel()-self.m[oi])
        for a in range(9):
            if a in ids:
                continue
            ai=site_indices([a])
            kc=self.k[np.ix_(ai,ai)].copy()
            m=self.m[ai].copy()
            cross=self.cross[...,ai].copy()
            if len(oi):
                ka=self.k[np.ix_(ai,oi)]
                kc-=ka@old_k[:,ai]
                m+=ka@old_delta
                cross-=np.einsum("lcsn,ni->lcsi",self.cross[...,oi],old_k[:,ai])
            kc=(kc+kc.T)/2
            dz=draws@np.linalg.cholesky(kc).T
            alpha=np.linalg.solve(kc,cross.reshape(-1,6).T).T.reshape(cross.shape)
            next_sd=np.sqrt(np.maximum(sd**2-(cross*alpha).sum(-1),1.e-6))
            post=mu[None]+np.einsum("ni,lcsi->nlcs",dz,alpha)
            candidates=list(ids)+[a]
            w=interpolation(self.x,self.sites,candidates)
            earlier=(.5*np.einsum("ci,ihs->cs",w[:,:-1],values)/2
                      if len(ids) else np.zeros((len(self.x),3)))
            tail=(m+dz).reshape(len(draws),2,3).mean(1)
            shift=np.repeat(earlier[None]+.5*w[None,:,-1,None]*tail[:,None],45,axis=-1)
            raw=absolute_normal(post,next_sd)
            changed=absolute_normal(post-shift[:,None],next_sd)
            apply=(raw-changed).mean((1,3))>.25
            risk=np.where(apply[:,None,:,None],changed,raw).mean((0,2,3))
            out[:,a]=base_by_law-risk-rate*prices[a]
        return out
