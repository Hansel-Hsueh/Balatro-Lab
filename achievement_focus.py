"""Specialize a previously validated shared policy with fresh matched games on its deck."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_budget_gate import qualify
from achievement_decks import check_gate,stage_path
from achievement_gate import certified
from achievement_shared import examples,openings,ordinary
from az_campaign import ROOT,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy,learnmodel,pack,update
from ladder_store import encode,sha


def main():
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    q.add_argument("--rounds",type=int,default=32)
    args=q.parse_args();stage=stage_path(args.back,args.stake)
    if certified(args.back,args.stake)[0]>=24:return
    previous=stage/"shared-1";decision=read(previous/"decision.json")
    previous_gate=read(previous/"summary.json")
    assert decision["qualified"] and 0<=previous_gate["wins"]<24
    parent=read(previous/"candidate.json")
    parent_hash=sha(encode(parent))
    assert parent_hash==previous_gate["candidate_sha256"] and parent["initial_attempt"]==sha(encode(check_gate(args.back,args.stake)[1]))
    d=stage/"focused-1";d.mkdir(exist_ok=True)
    plan=dict(parent=parent_hash,previous_gate=sig(previous/"gate.json"),rounds=args.rounds,groups=48,replicas=3,
              source=sig(__file__),tag=f"FOCUSED-SHARED-{args.back}-{args.stake}-DEC03",
              checkpoints=[args.rounds//2,args.rounds],reference="last validated shared policy on the same deck")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    p=read(d/f"candidate{last:02}.json") if last else parent
    model,c,params=learnmodel(p);opt=torch.optim.AdamW(params.values(),lr=.00018,weight_decay=.008)
    if last:opt.load_state_dict(torch.load(d/f"optimizer{last:02}.pt",weights_only=True))
    for t in range(last,args.rounds):
        acting,c=deploy(p);ss=[s for s in seeds(plan["tag"],48,48*t) for _ in range(3)]
        rows=[];data=[]
        for off in (0,72):
            rr,trace=openings(acting,c,p,ss[off:off+72],47289+t*100+off)
            rows.extend(rr);data.extend(examples(rr,trace))
        del acting
        stats=update(model,params,opt,data,98122+t,8800)
        p=dict(parent,lowrank=pack(params),focus_source=plan["source"],focus_parent=parent_hash,focus_round=t+1)
        write(d/f"games{t+1:02}.json",rows);write(d/f"fit{t+1:02}.json",stats)
        torch.save(opt.state_dict(),d/f"optimizer{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("Focused policy",args.back,args.stake,t+1,len(rows),flush=True)
    held={}
    for label,n in [("A",64),("B",80)]:
        ref=read(previous/f"held-{label}-{decision['best']}.json")
        ss=seeds(f"GENERIC-HELD-{args.back}-{args.stake}-{label}",n)
        assert {r["seed"] for r in ref}==set(ss)
        held[label]={}
        for t in (plan["checkpoints"] if label=="A" else [best]):
            f=d/f"held-{label}-{t}.json";p=read(d/f"candidate{t:02}.json")
            if not f.exists():write(f,ordinary(p,ss))
            held[label][t]=paired(read(f),ref)
            write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda k:held[label][k]["wins"])
            if held[label][best]["wins"]<=held[label][best]["baseline"]:break
    c=held.get("B",{}).get(best)
    ready=bool(c and c["wins"]>c["baseline"])
    write(d/"decision.json",dict(first=held["A"],best=best,confirm=c,qualified=ready))
    print("Focused development",args.back,args.stake,held,flush=True)
    if ready and certified(args.back,args.stake)[0]<24:
        qualify(args.back,args.stake,folder="focused-1",alternative=ordinary)


if __name__=="__main__":main()
