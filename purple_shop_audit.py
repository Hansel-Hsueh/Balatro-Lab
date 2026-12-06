"""Check public shop reconstruction and critic choices against independent completed training histories."""
import numpy as np
import torch
from az_campaign import ROOT,az,read,sig,write
from purple_branch_fit import OUT,load_games
from purple_critic_probe import cases
from purple_public_shop import reconstruct
from purple_shop_search import BINARY,CHECK,scores


def main():
    root=OUT/"critic-pilot";prior=read(root/"result.json");assert prior["eligible"]
    allgames=load_games(read(OUT/"plan.json"));first=cases(allgames)
    familiar={r[1] for _,r in first};extra=cases({k:v for k,v in allgames.items() if k[2] not in familiar});del allgames
    tasks=[("fidelity",q) for q in first]+[("fresh",q) for q in extra]
    plan=dict(source=sig(__file__),engine=sig(BINARY),view=sig(ROOT/"purple_public_shop.py"),search=sig(ROOT/"purple_shop_search.py"),
              comparison=sig(root/"result.json"),fidelity=len(first),fresh=len(extra),threshold=.05,
              rule="coverage>=80%; >=97% matched legal moves; >=99% public core counters; high-margin fidelity>=80%; separate high-margin outcomes>55% on >=15 cases")
    pf=root/"public-plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    records=[];torch.set_num_threads(2)
    for off in range(0,len(tasks),12):
        fp=root/f"public-batch-{off:03}.json"
        if fp.exists():records+=read(fp);continue
        batch=[];source=[];projected=[];selected=[]
        for role,(fold,(_,seed,back,stake,pre,a,b)) in tasks[off:off+12]:
            g=az.Game(seed,back,stake,False)
            for move in pre:g.step(move)
            ob=g.encode(0,True,True,False);new=reconstruct(ob,back,stake)
            row=dict(role=role,seed=seed,back=back,stake=stake,built=new is not None,legal=False,counters=False)
            batch.append(row)
            if new is None:continue
            row["legal"]={a,b}<=set(new.legal_codes())
            synthetic=new.encode(0,True,True,False)
            idx=[0,1,7,10,11,12,13,14,20]
            row["counters"]=bool(np.allclose(ob["glob_f"][idx],synthetic["glob_f"][idx],atol=1.e-4))
            if not row["legal"]:continue
            tag=f"{back}-{stake}-{round(ob['glob_f'][0]*8)}-{round(ob['glob_f'][1]*24)}"
            source.append((g,tag,[a,b]));projected.append((new,tag,[a,b]));selected.append(row)
        real=scores(source);fake=scores(projected)
        for row,x,y in zip(selected,real,fake):
            row["source_margin"]=float((x[:,0]-x[:,1]).mean());row["public_margin"]=float((y[:,0]-y[:,1]).mean())
        write(fp,batch);records+=batch
    built=[r for r in records if r["built"]];legal=[r for r in built if r["legal"]]
    high=[r for r in legal if r["role"]=="fidelity" and abs(r["public_margin"])>=.05]
    unseen=[r for r in legal if r["role"]=="fresh" and abs(r["public_margin"])>=.05]
    stats=dict(attempted=len(records),built=len(built),legal=len(legal),public_counters=sum(r["counters"] for r in built),
            fidelity_cases=len(high),same_preference=sum((r["source_margin"]>0)==(r["public_margin"]>0) for r in high),
            new_high_margin_cases=len(unseen),new_preferred_winning_branches=sum(r["public_margin"]>0 for r in unseen))
    stats["eligible"]=bool(len(built)>=.8*len(records) and len(legal)>=.97*len(built) and stats["public_counters"]>=.99*len(built)
                     and high and stats["same_preference"]>=.8*len(high) and len(unseen)>=15 and stats["new_preferred_winning_branches"]>.55*len(unseen))
    write(CHECK,dict(stats,plan=sig(pf)));print(stats,flush=True)


if __name__=="__main__":main()
