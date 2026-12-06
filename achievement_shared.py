"""Train a common policy backbone for the currently difficult real deck/stake pairs."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_decks import BACKS,LAB,check_gate,episodes,inventory,proof,stage_path
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import Specialist,deploy,learnmodel,optimizer_data,pack,update
from ladder_store import encode,sha,verdict


class BasePolicy(Specialist):
    def __init__(self,model,p,key):
        self.base=self.wrap=model
        self.p=p
        Actor.__init__(self,p["w"],model,True,np.random.default_rng(key))

    def __del__(self):
        pass


def openings(model,c,p,ss,key):
    n=len(ss);back,stake=p["back"],p["stake"]
    env=make_env(c,num_envs=n,seed=42810,backs=[back],stakes=[stake],endless=False,max_ante=8,
                 threads=4,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
    env.set_seeds(list(range(n)),ss)
    actor=BasePolicy(model,p,key)
    active=np.ones(n,bool);rows=[None]*n;trace=[[] for _ in ss];returns=np.zeros((n,4))
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,examples=actor.act(env,active)
        kind=env.ops[np.arange(n),op,0]
        special={i:(env.game(int(i)),actioncode(env.ops[i,op[i]],cm[i],ds[i]))
                 for i in np.flatnonzero(active&(env.glob_f[:,0]==1)&(env.glob_f[:,29]>.5)&(kind==6))}
        _,done,tr=env.step(op,cm,ds)
        assert not np.any(tr&active)
        end={r[0]:r for r in env.pop_episodes()};last=env.audit_last()
        for i in np.flatnonzero(active):
            a=last[i]
            clear=bool(a[2] and a[6]==4 and a[5]>a[0] and a[13]==a[14]+1)
            won=int(a[9] and clear and a[0]==8)
            diff=max(0.,min(1.,a[7]/max(1,a[3]))-min(1.,a[4]/max(1,a[3])))
            reward=(won,.035*int(clear and a[0]<8),.002*diff*float(a[12]),0.)
            returns[i]+=reward
            x=examples.get(i)
            if x is not None or any(reward):trace[i].append((int(a[0]),int(a[1]),x,reward))
            if done[i]:
                pr=proof(a,special.get(i));ep=end[i]
                assert verdict(pr)==won==ep[5]==returns[i,0] and ep[1]==ss[i] and ep[2:4]==(back,stake)
                assert not ep[9] and not ep[10]
                rows[i]=dict(back=back,stake=stake,seed=ss[i],win=won,ret=returns[i].tolist(),proof=pr)
                active[i]=False
    assert not active.any() and env.invalid_actions()==0
    return rows,trace


def examples(rr,tr):
    payoff=lambda r:r["win"]+.45*sum(r["ret"][1:])
    grouped=defaultdict(list)
    for r in rr:grouped[r["seed"]].append(payoff(r))
    out=[]
    for r,trace in zip(rr,tr):
        pay=grouped[r["seed"]];assert len(pay)==3
        advantage=payoff(r)-(sum(pay)-payoff(r))/2
        for sample,adv,value in optimizer_data([trace],[r]):
            out.append((sample,.65*adv+.35*advantage,value))
    return out


def ordinary(p,ss):
    m,c=deploy(p)
    return episodes(m,c,p,ss)[0]


def evaluate_stage(base,plan,central):
    from achievement_budget_gate import qualify
    back,stake=base["back"],base["stake"]
    st=stage_path(back,stake);d=st/"shared-1";d.mkdir(exist_ok=True)
    decision=d/"decision.json"
    if not decision.exists():
        held={}
        for label,n in [("A",64),("B",80)]:
            ss=seeds(f"GENERIC-HELD-{back}-{stake}-{label}",n)
            prior=st/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
            if not prior.exists():
                prior=d/f"baseline-{label}.json"
                if not prior.exists():write(prior,ordinary(base,ss))
            reference=read(prior)
            assert set(ss)=={r["seed"] for r in reference}
            held[label]={}
            for turn in (plan["checks"] if label=="A" else [best]):
                backbone=central/f"candidate{turn:02}.json"
                p=dict(base,lowrank=read(backbone)["lowrank"],initial_attempt=sha(encode(base)),
                       joint_source=sig(__file__),joint_policy=sha(backbone.read_bytes()),joint_round=turn)
                cp=d/f"candidate{turn:02}.json"
                if not cp.exists():write(cp,p)
                else:assert read(cp)==p
                fp=d/f"held-{label}-{turn}.json"
                if not fp.exists():write(fp,ordinary(p,ss))
                held[label][turn]=paired(read(fp),reference)
                write(d/"development.json",held)
            if label=="A":
                best=max(held[label],key=lambda t:held[label][t]["wins"])
                if held[label][best]["wins"]<=held[label][best]["baseline"]:break
        confirm=held.get("B",{}).get(best)
        ready=bool(confirm and confirm["wins"]>confirm["baseline"])
        write(decision,dict(first=held["A"],best=best,confirm=confirm,qualified=ready))
    result=read(decision)
    print("Shared assessment",back,stake,result["qualified"],flush=True)
    if result["qualified"] and not (st/"native-win.json").exists():
        from achievement_gate import certified
        if certified(back,stake)[0]<24:
            qualify(back,stake,folder="shared-1",alternative=ordinary)


def main():
    q=argparse.ArgumentParser();q.add_argument("--rounds",type=int,default=32)
    args=q.parse_args();central=ROOT/"runs/achievement-training/shared-first";central.mkdir(exist_ok=True,parents=True)
    path=central/"plan.json"
    if path.exists():
        plan=read(path)
        assert plan["rounds"]==args.rounds and plan["source"]==sig(__file__)
    else:
        cases=[]
        for back,wins in sorted(inventory().items()):
            stake=max(wins,default=0)+1
            if back not in BACKS or not 1<=stake<=8:continue
            st=stage_path(back,stake)
            if not (st/"summary.json").exists():continue
            count,base=check_gate(back,stake)
            if count<24 and not base.get("lowrank") and "budget" not in base and "tag_weights" not in base:
                cases.append((back,stake,sha(encode(base))))
        assert len(cases)>=3
        plan=dict(cases=cases,rounds=args.rounds,source=sig(__file__),groups_per_case=12,replicas=3,
                  checks=[args.rounds//2,args.rounds],tag="JOINT-DECK-DEC03-LOWRANK")
        write(path,plan)
    parents=[]
    for back,stake,h in plan["cases"]:
        base=check_gate(back,stake)[1]
        assert sha(encode(base))==h
        parents.append(base)
    last=max((int(f.stem[9:]) for f in central.glob("candidate*.json")),default=0)
    net=read(central/f"candidate{last:02}.json") if last else {}
    model,c,params=learnmodel(net)
    opt=torch.optim.AdamW(params.values(),lr=.00019,weight_decay=.008)
    if last:opt.load_state_dict(torch.load(central/f"optimizer{last:02}.pt",weights_only=True))
    for t in range(last,args.rounds):
        behavior,c=deploy(net)
        allrows=[];data=[]
        rng=np.random.default_rng(374102+t)
        for ix in rng.permutation(len(parents)):
            parent=parents[ix];tag=f"{plan['tag']}-{parent['back']}-{parent['stake']}"
            ss=[s for s in seeds(tag,12,12*t) for _ in range(3)]
            rr,tr=openings(behavior,c,parent,ss,18012+int(ix)*100+t)
            allrows.extend(rr)
            ex=examples(rr,tr)
            data.extend(ex[j] for j in rng.permutation(len(ex))[:1100])
        del behavior
        fit=update(model,params,opt,data,87331+t,12500)
        net=dict(lowrank=pack(params),round=t+1,source=plan["source"])
        torch.save(opt.state_dict(),central/f"optimizer{t+1:02}.pt")
        write(central/f"games{t+1:02}.json",allrows);write(central/f"fit{t+1:02}.json",fit)
        write(central/f"candidate{t+1:02}.json",net)
        print("Shared training",t+1,len(allrows),"games across",len(parents),"decks",flush=True)
    for p in sorted(parents,key=lambda x:(-x["stake"],x["back"])):
        evaluate_stage(p,plan,central)


if __name__=="__main__":main()
