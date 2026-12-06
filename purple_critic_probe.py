"""Measure the frozen state's value predictions on held-out matched precedents before using it in shops."""
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
import torch
from az_campaign import ROOT,az,read,sig,write,WEIGHTS
from az_look import Look
from antezero_agent.runtime import load_model
from purple_branch_fit import OUT,load_games


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def cases(games):
    groups=defaultdict(list)
    for (back,stake,seed),paths in games.items():
        fold=int(h("purple-critic-untuned/"+seed)[:8],16)%5
        if fold not in (1,3) or len(set(paths.values()))!=2:continue
        branches=defaultdict(set)
        wins=[a for a in paths if paths[a]];loss=[a for a in paths if not paths[a]]
        for a in wins:
            for b in loss:
                idx=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                if idx is None:continue
                p,q=a[idx],b[idx];allowed={"buy","sell_joker","open","end_shop","reroll","redeem","buy_use"}
                if not all(z.split()[0] in allowed for z in (p,q)):continue
                branches[a[:idx]].add((p,q))
        possible=[(h(repr((pre,p,q))),pre,p,q) for pre,moves in branches.items() for p,q in moves if (q,p) not in moves]
        if possible:
            _,pre,p,q=min(possible)
            groups[fold].append((h(seed+back+str(stake)),seed,back,stake,pre,p,q))
    return [(fold,row) for fold,items in sorted(groups.items()) for row in sorted(items)[:160]]


def main():
    d=OUT/"critic-pilot";d.mkdir(exist_ok=True)
    pf=OUT/"plan.json";plan=dict(source=sig(__file__),training_manifest=sig(pf),model=sig(WEIGHTS),
              folds=[1,3],limit_per_fold=160,worlds=4,rule="more than 53% on both grouped folds and more than 55% pooled")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    pool=load_games(read(pf));tasks=cases(pool);del pool
    model,_,_=load_model(WEIGHTS);critic=Look(model,torch.load(WEIGHTS,map_location="cpu",weights_only=True),4)
    torch.set_num_threads(2);out=[]
    with torch.inference_mode():
        for offset in range(0,len(tasks),8):
            fp=d/f"batch-{offset:03}.json"
            if fp.exists():out+=read(fp);continue
            part=tasks[offset:offset+8];obs=[];meta=[];panel=[]
            for i,(fold,(_,seed,back,stake,pre,a,b)) in enumerate(part):
                g=az.Game(seed,back,stake,False)
                for ac in pre:g.step(ac)
                assert g.phase=="shop" and {a,b}<=set(g.legal_codes())
                for k in range(4):
                    shell=g.clone();shell.resample_hidden(f"PAIRED-CRITIC-FUTURE-{offset+i}-{k}")
                    for j,move in enumerate((a,b)):
                        branch=shell.clone();branch.step(move)
                        obs.append(branch.encode(0,False,True,False));meta.append((i,k,j))
                panel.append(dict(seed=seed,fold=fold,back=back,stake=stake,winning_move=a,losing_move=b))
            val=critic.worth(obs);scores=np.zeros((len(part),4,2))
            for key,v in zip(meta,val):scores[key]=v
            for m,score in zip(panel,scores):
                m["predicted_delta"]=float(np.mean(score[:,0]-score[:,1]))
            write(fp,panel);out+=panel
    critic.close()
    good=lambda r:1. if r["predicted_delta"]>0 else .5 if r["predicted_delta"]==0 else 0.
    byfold={str(f):[good(r) for r in out if r["fold"]==f] for f in (1,3)}
    acc={f:sum(v)/len(v) for f,v in byfold.items()};mean=float(np.mean([good(r) for r in out]))
    write(d/"result.json",dict(cases=len(out),accuracy=acc,pooled=mean,eligible=min(acc.values())>.53 and mean>.55))
    print(read(d/"result.json"),flush=True)


if __name__=="__main__":main()
