"""Estimate the value of visible builds using completed training games only."""
import hashlib
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from az_campaign import ROOT, az, read, sig, write
from blue_priority import DECKS
from native_visible import CENTER,H

OUT=ROOT/"runs/achievement-training/blue-visible-builds"
NPAIR=96


def pair_index(a,b):
    return (min(a,b)*173+max(a,b)*31+13)%NPAIR


def sources():
    base=ROOT/"runs/achievement-decks"
    return sorted(f for pattern in ("b_*/stake-*/teacher-shop-*/train-1.json",
                                    "b_*/stake-*/public-guard-*/train-incumbent.json")
                  for f in base.glob(pattern))


def design(obs,back,stake):
    ids=obs["tok_i"][:int(obs["n_tokens"])];v=obs["tok_f"][:len(ids)]
    owned=np.flatnonzero((ids[:,0]==2)&(ids[:,1]>=2)&(ids[:,1]<152))
    hand=ids[:,0]==10; f=obs["glob_f"];a=float(f[0]);cash=float(f[7])
    levels=np.zeros(12);plays=np.zeros(12)
    for row,item in zip(ids[hand],v[hand]):
        h=int(row[1])-CENTER[H[0]]
        if 0<=h<12:
            levels[h]=np.log1p(max(0,float(item[0])*10-1));plays[h]=max(0,float(item[3]))
    baseline=np.r_[1.,a,cash,min(2,cash),stake/8,len(owned)/5,
                   np.clip(f[155:161],-3,3),float(f[10]),sum(v[owned,16]),sum(v[owned,18]),np.eye(len(DECKS))[DECKS.index(back)],plays]
    one=np.zeros(150);pair=np.zeros(NPAIR);keys=[int(ids[k,1])-2 for k in owned]
    for i,j in enumerate(keys):
        one[j]+=1
        for k in keys[:i]:pair[pair_index(j,k)]+=1
    return np.r_[baseline,one,pair,levels]


def fit(x,y):
    # Strong shrinkage for hashed pairs with limited support.
    penalty=np.full(x.shape[1],7.);penalty[0]=.05;penalty[-12-NPAIR:-12]=26.
    beta=np.zeros(x.shape[1])
    for _ in range(14):
        pr=1/(1+np.exp(-np.clip(x@beta,-22,22)));w=np.maximum(.0002,pr*(1-pr))
        step=np.linalg.solve((x.T*w)@x+np.diag(penalty),x.T@(y-pr)-penalty*beta)
        beta+=step
        if np.linalg.norm(step)<1.e-6:break
    return beta


def main():
    OUT.mkdir(exist_ok=True,parents=True);inputs=sources()
    hashes={f.relative_to(ROOT).as_posix():sig(f) for f in inputs}
    target=OUT/"values.json"
    if target.exists():
        assert read(target)["sources"]==hashes and read(target)["source"]==sig(__file__)
        return
    seen=set();states={j:[] for j in range(3)}
    for f in inputs:
        for row in read(f):
            seed=row["seed"];back=row["back"];stake=row["stake"]
            if seed in seen:continue
            seen.add(seed);g=az.Game(seed,back,stake,False);antes=set()
            validation=int(hashlib.sha256(("build-fit/"+seed).encode()).hexdigest()[:8],16)%5==0
            for action in row["tape"]:
                if action=="end_shop" and g.ante not in antes:
                    ante=g.ante;antes.add(ante)
                    obs=g.encode(0,False,True,False)
                    states[(ante>2)+(ante>5)].append((design(obs,back,stake),row["win"],validation))
                g.step(action)
            assert g.is_terminal() and bool(g.run_won)==bool(row["win"]) and g.chips==row["proof"]["score"]
        print("Verified training openings",f.parent.parent.parent.name,len(seen),flush=True)
    results=[];diagnostics=[]
    for phase,rows in states.items():
        x,y,h=(np.asarray(v) for v in zip(*rows));assert len(x)>800 and h.sum()>100
        partial=fit(x[~h],y[~h]);forecast=1/(1+np.exp(-np.clip(x[h]@partial,-22,22)))
        diagnostics.append(dict(rows=len(y),held=int(h.sum()),held_brier=float(np.mean((forecast-y[h])**2)),
                                constant_brier=float(np.mean((y[h]-y[~h].mean())**2))))
        b=fit(x,y);k=x.shape[1]-150-NPAIR-12
        results.append(dict(joker=b[k:k+150].tolist(),pair=b[k+150:-12].tolist(),hand=b[-12:].tolist()))
    write(target,dict(source=sig(__file__),sources=hashes,training_seeds=sorted(seen),results=results,metrics=diagnostics))
    print("Frozen public build weights",len(seen),diagnostics,flush=True)


if __name__=="__main__":main()
