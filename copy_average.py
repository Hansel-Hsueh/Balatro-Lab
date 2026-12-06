"""Fit a compressed mixture of learned Purple adapters on matched full training games."""
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import read,seeds,sig,write
from copy_blue_select import paired
from copy_portfolio import PortfolioActor
from copy_rescue import go
from copy_session import OUT
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import LAYERS,RANK,deploy,pack,unpack
from ladder_store import encode,sha


def compress(parts,weights):
    # QR reduces the SVD to the sum of the small adapter ranks. Compress
    # the actual B @ A updates; separately averaging factors is basis-dependent.
    left=np.concatenate([value[0]*weight for value,weight in zip(parts,weights)],axis=1)
    right=np.concatenate([value[1] for value in parts],axis=0)
    ql,rl=np.linalg.qr(left,mode="reduced")
    qr,rr=np.linalg.qr(right.T,mode="reduced")
    u,s,v=np.linalg.svd(rl@rr.T,full_matrices=False)
    take=min(RANK,len(s));factor=np.sqrt(s[:take])
    b=(ql@u[:,:take])*factor
    a=(factor[:,None]*v[:take])@qr.T
    if take<RANK:
        b=np.pad(b,((0,0),(0,RANK-take)))
        a=np.pad(a,((0,RANK-take),(0,0)))
    return b.astype(np.float32),a.astype(np.float32)


def mix(parents,enc,head):
    params={}
    for tag in LAYERS:
        w=enc if tag in ("att","out","exp","con") else head
        b,a=compress([(p[tag+".B"],p[tag+".A"]) for p in parents],w)
        params[tag+".B"],params[tag+".A"]=torch.from_numpy(b),torch.from_numpy(a)
    for key in parents[0]:
        if key in params:continue
        weights=enc if key.startswith("out_norm.") else head
        mean=sum(float(weight)*p[key] for weight,p in zip(weights,parents)).astype(np.float32)
        params[key]=torch.from_numpy(mean)
    return pack(params)


def quick(p,cohort):
    model,cfg=deploy(p);net=Delta();net.restore(p["delta"]);net.eval()
    rows,_=run(model,cfg,cohort,p["w"],9,p["level"],len(cohort),False,0,0,True,
               stake=p["stake"],actor_cls=PortfolioActor,actor_kw=dict(p=p,net=net,stats={}),skip=True)
    return rows


def main():
    d=OUT/"stake-6-adapter-mixture"
    d.mkdir(exist_ok=True)
    first=OUT/"stake-6-backbone-first"
    late=OUT/"stake-6-late-paired"
    locations=[first/"init.json",first/"candidate12.json",first/"candidate24.json",
               late/"candidate16.json",late/"candidate32.json"]
    options=[read(ROOT/f"runs/ladder/stake6Portfolio1/candidate{k:02}.json")["option"] for k in (9,18)]
    p0=read(locations[1])
    plan=dict(source=sig(__file__),ancestors=[sig(f) for f in locations],mixtures=12,
              selection=[64,112],full_development=[64,80],reference=sha(encode(p0)),
              rule="top four by training panel 1; best combined training wins, then full matched development")
    if (d/"plan.json").exists():assert plan==read(d/"plan.json")
    else:write(d/"plan.json",plan)
    parents=[{k:v.numpy() for k,v in unpack(read(f)["lowrank"]).items()} for f in locations]
    for i in range(1,plan["mixtures"]+1):
        dst=d/f"candidate{i:02}.json"
        if dst.exists():continue
        rng=np.random.default_rng(873021+i)
        prior=np.array([2.2,3.5,1.2,1.85,.95])
        enc=rng.dirichlet(prior)
        head=.38*enc+.62*rng.dirichlet(prior)
        blend=rng.uniform(0,.48) if i%3 else 0.
        market=options[i%2]
        opt=(1.-blend)*np.array(p0["option"])+blend*np.array(market)
        p=dict(p0,lowrank=mix(parents,enc,head),option=opt.tolist(),
               mixture=dict(source=plan["source"],ancestors=plan["ancestors"],encoder=enc.tolist(),
                            readout=head.tolist(),option_weight=blend,option_source_round=(9,18)[i%2]))
        write(dst,p)
    scores={}
    candidates=list(range(1,plan["mixtures"]+1))
    for phase,num in enumerate(plan["selection"]):
        cohort=seeds(f"PURPLE-TRAIN-ADAPTER-MIX-DEC03-{phase}",num)
        baseline_path=d/f"train-{phase}-incumbent.json"
        if not baseline_path.exists():write(baseline_path,quick(p0,cohort))
        baseline=read(baseline_path)
        for k in candidates:
            fp=d/f"train-{phase}-{k:02}.json"
            if not fp.exists():write(fp,quick(read(d/f"candidate{k:02}.json"),cohort))
            r=paired(read(fp),baseline)
            scores.setdefault(k,[]).append(r)
            write(d/"training-comparison.json",scores)
            print("Purple low-rank mixture",phase,k,r,flush=True)
        candidates=sorted(candidates,key=lambda k:-sum(r["wins"] for r in scores[k]))[:4]
    best=candidates[0];candidate=d/f"candidate{best:02}.json";p=read(candidate);m,c=deploy(p)
    dev={}
    for label,reference in [("A","dev"),("B","confirm")]:
        ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
        base=read(OUT/f"stake-6-backbone-12-{reference}/games01.json")
        fp=d/f"study-{label}.json"
        if not fp.exists():write(fp,go(m,c,p,ss,len(ss)))
        rr=read(fp);dev[label]=paired(rr,base)
        tapes={r["seed"]:r["tape"] for r in base}
        dev[label]["changed_games"]=sum(tapes[r["seed"]]!=r["tape"] for r in rr)
        write(d/"development.json",dev)
        if dev[label]["wins"]<=dev[label]["baseline"]:break
    confirmed="B" in dev and dev["B"]["wins"]>dev["B"]["baseline"]
    write(d/"decision.json",dict(best=best,confirmed=confirmed,development=dev,candidate=sha(encode(p))))
    print("Mixture comparison",dev,flush=True)


if __name__=="__main__":main()
