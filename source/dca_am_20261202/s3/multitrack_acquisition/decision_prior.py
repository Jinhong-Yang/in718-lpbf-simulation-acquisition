"""Reusable outcome-free price-aware multitrack acquisition on the frozen 512 response draws."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def action_values(delta,sigma):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid common uncertainty scale")
    lower=np.minimum(np.abs(delta-sigma).mean(-1),np.abs(delta+sigma).mean(-1))-3*sigma
    return np.maximum(lower,0.).mean(-1)


def choose(values,counts,price):
    if price < 0 or not np.isfinite(price) or values.shape != (2,len(counts)):
        raise ValueError("Invalid acquisition objective")
    nets=np.stack([values[0]-price*counts, values.min(axis=0)-2*price*counts])
    winners=np.argmax(nets,axis=-1)
    return tuple(int(i) for i in winners), tuple(float(nets[k,j]) for k,j in enumerate(winners))


class Prior:
    def __init__(self, folder=HERE):
        contract=folder/"prior_design.json"
        self.design=read(contract)
        with zipfile.ZipFile(folder/"dca_multitrack_acquisition_prior.zip") as z:
            raw=z.read("prior_inputs.npz")
            if hashlib.sha256(raw).hexdigest()!=self.design["arrays_sha256"] or z.read(contract.name)!=contract.read_bytes():
                raise ValueError("Input prior does not match packed design")
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            self.arrays=dict(a)
        manifest=folder/"results/prior_manifest.json"
        issued=read(manifest)
        if issued["input_design_sha256"]!=sha(contract) or "H200" not in issued["device"]:
            raise ValueError("H200 prior result has a different design")
        rp=manifest.parent/"response_draws.npz"
        if sha(rp)!=issued["files"][rp.name]:
            raise ValueError("Prior response draw hash mismatch")
        with np.load(rp,allow_pickle=False) as z:
            draws=z["prior_residual_draws"].mean(axis=2)
        self.deltas=.5*np.einsum("bmgp,ldps->blmdgs",self.arrays["weights"],draws,optimize=True).reshape(12,2,46,512,12)
        self.price=self.design["primary_one_site_price_um"]

    def select(self,block,mean_depth,price=None):
        if mean_depth <= 0 or not np.isfinite(mean_depth):
            raise ValueError("The nominal discrepancy price requires a positive campaign mean base depth")
        b=int(block)-1
        if not 0<=b<12:
            raise ValueError("Unknown synthetic geometry block")
        values=action_values(self.deltas[b],.05*mean_depth)
        return choose(values,self.arrays["site_count"],self.price if price is None else price)
