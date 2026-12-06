"""Replicate projected shop preferences on another fixed set of previously unused training seeds."""
from collections import defaultdict
import numpy as np
import torch
from az_campaign import read,write,sig,az
from purple_branch_fit import OUT,load_games
from purple_critic_probe import h
from purple_public_shop import reconstruct
from purple_shop_search import BINARY,CHECK,scores

DEST=CHECK.with_name("public-confirmation.json")


def select(games,seen):
    candidates={}
    allowed={"buy","sell_joker","open","end_shop","reroll","redeem","buy_use"}
    for (back,stake,seed),paths in games.items():
        if seed in seen or len(set(paths.values()))<2:continue
        moves=defaultdict(set)
        for a,w in paths.items():
            if not w:continue
            for b,lost in paths.items():
                if lost:continue
                i=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                if i is not None and a[i].split()[0] in allowed and b[i].split()[0] in allowed:moves[a[:i]].add((a[i],b[i]))
        choices=[(h(repr((pre,u,v,back,stake))),back,stake,seed,pre,u,v) for pre,pairs in moves.items()
                     for u,v in pairs if (v,u) not in pairs]
        if choices:
            row=min(choices)
            if seed not in candidates or row[0]<candidates[seed][0]:candidates[seed]=row
    return sorted(candidates.values(),key=lambda z:h("PRESPEC-SHOP-REPLICATION/"+z[3]))[:256]


def main():
    d=CHECK.parent/"replication";d.mkdir(exist_ok=True)
    prior=read(CHECK);original=[r for f in CHECK.parent.glob("public-batch-*.json") for r in read(f)]
    used={r["seed"] for r in original}
    cases=select(load_games(read(OUT/"plan.json")),used)
    assert len({z[3] for z in cases})==len(cases) and not used&{z[3] for z in cases}
    plan=dict(prior=sig(CHECK),source=sig(__file__),binary=sig(BINARY),margin=.05,limit=256,
              panel=[(z[1],z[2],z[3],h(repr(z[4:]))) for z in cases],
              rule="at least 32 new high-margin cases, >55% in this new cohort and >55% across all unseen cases; retain original fidelity and legal checks")
    # Store ordinary JSON lists in the protocol so it remains identical after reloading.
    plan["panel"]=[list(z) for z in plan["panel"]]
    pf=d/"plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    torch.set_num_threads(2);rows=[]
    for off in range(0,len(cases),12):
        fp=d/f"batch-{off:03}.json"
        if fp.exists():rows+=read(fp);continue
        part=[];jobs=[];matched=[]
        for _,back,stake,seed,pre,a,b in cases[off:off+12]:
            g=az.Game(seed,back,stake,False)
            for move in pre:g.step(move)
            o=g.encode(0,True,True,False);synthetic=reconstruct(o,back,stake)
            r=dict(seed=seed,built=synthetic is not None,legal=False);part.append(r)
            if synthetic is None:continue
            r["legal"]={a,b}<=set(synthetic.legal_codes())
            if not r["legal"]:continue
            tag=f"{back}-{stake}-{round(o['glob_f'][0]*8)}-{round(o['glob_f'][1]*24)}"
            jobs.append((synthetic,tag,[a,b]));matched.append(r)
        for r,v in zip(matched,scores(jobs)):r["margin"]=float((v[:,0]-v[:,1]).mean())
        write(fp,part);rows+=part
    hi=[r for r in rows if abs(r.get("margin",0))>=.05]
    wins=sum(r["margin"]>0 for r in hi);n=len(hi)
    earlier=prior["new_high_margin_cases"];early_w=prior["new_preferred_winning_branches"]
    built=sum(r["built"] for r in rows);legal=sum(r["legal"] for r in rows)
    good=bool(n>=32 and wins>.55*n and wins+early_w>.55*(n+earlier) and built>=.8*len(rows) and legal>=.97*built and
              prior["public_counters"]>=.99*prior["built"] and prior["same_preference"]>=.8*prior["fidelity_cases"])
    result=dict(plan=sig(pf),original=sig(CHECK),cases=len(rows),built=built,legal=legal,new_high_margin=n,new_correct=wins,
                total_high_margin=n+earlier,total_correct=wins+early_w,eligible=good)
    write(DEST,result);print(result,flush=True)


if __name__=="__main__":main()
