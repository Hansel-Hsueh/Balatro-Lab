"""Train when two independent policies may override a third policy's proposed legal move."""
from pathlib import Path
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from achievement_phase_policy import RoutedActor,buckets,play
from achievement_shared import ordinary
from az_campaign import ROOT,actioncode,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha


def validate(p):
    from achievement_phase_policy import validate as validate_experts
    validate_experts(p)
    assert p["vote_source"]==sig(__file__) and len(p["vote_rules"])==6 and set(p["vote_rules"])<={0,1}


class VoteActor(RoutedActor):
    def __init__(self,p):
        validate(p);super().__init__(p)
        self.design=np.array([p["vote_rules"]])

    def act(self,e,active):
        phase=buckets(e.glob_i[:,0],np.rint(e.glob_f[:,0]*8))
        enabled=(self.design[0,phase] if self.assignment is None else self.design[self.assignment,phase]).astype(bool)
        base=self.actors[0].act(e,active)
        enabled &= active & ((e.n_ops!=1)|(e.ops[:,0,2]>0)|(e.ops[:,0,6]>0))
        if not enabled.any():return base
        second,third=[a.act(e,enabled) for a in self.actors[1:]]
        op,cm,ds,_=base
        for i in np.flatnonzero(enabled):
            o,c,d=(x[i] for x in second[:3]);u,v,w=(x[i] for x in third[:3])
            if op[i]==o and cm[i]==c and ds[i]==d:continue
            if (o==u and c==v and d==w) or actioncode(e.ops[i,o],c,d)==actioncode(e.ops[i,u],v,w):
                op[i],cm[i],ds[i]=o,c,d
        return base


def evaluate(p,ss):
    a=VoteActor(p)
    return play(a,p,ss,np.array([p["vote_rules"]]),np.zeros(len(ss),int),True)


def train(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    _,base=check_gate(back,stake);stage=stage_path(back,stake)
    if any(k in base for k in ("phase_choices","budget","tag_weights","specialist_source","market_student","round_policy")):return
    parent=base;prefix=stage/"shared-1"
    if (prefix/"gate.json").exists():parent=read(prefix/"candidate.json")
    paths=[(ROOT/"runs/achievement-decks/b_magic/stake-5/focused-1/candidate32.json"),
           (ROOT/"runs/achievement-decks/b_black/stake-3/focused-1/candidate32.json"),
           (ROOT/"runs/achievement-training/shared-first/candidate16.json")]
    weights=[parent.get("lowrank","")]
    for f in paths:
        value=read(f)["lowrank"]
        if value not in weights:weights.append(value)
        if len(weights)==3:break
    assert len(weights)==3
    p={k:base[k] for k in ("back","stake","source","backbone","engine","parent")}
    p.update(w=parent["w"],initial_attempt=sha(encode(base)),phase_source=sig(ROOT/"achievement_phase_policy.py"),
             phase_choices=[0]*6,phase_experts=[dict(lowrank=v,weight_digest=sha(v.encode())) for v in weights],
             vote_source=sig(__file__),vote_rules=[1]*6)
    plan=dict(source=p["vote_source"],parent=sha(encode(parent)),weights=[x["weight_digest"] for x in p["phase_experts"]],
              rounds=6,groups=30,variants=6,finalist_groups=80)
    dest=stage/"vote-1";dest.mkdir(exist_ok=True)
    if (dest/"plan.json").exists():assert read(dest/"plan.json")==plan
    else:write(dest/"plan.json",plan)
    actor=VoteActor(p);anchor=(1,)*6;rank={};rng=np.random.default_rng(197659)
    def batch(ss,opts,full=False):
        return play(actor,p,[s for s in ss for _ in opts],np.array(opts),
                    np.tile(np.arange(len(opts)),len(ss)),full)
    for t in range(plan["rounds"]):
        opts=[anchor,(0,)*6] if any(anchor) else [anchor,(1,)*6]
        variations=[(t+j)%6 for j in range(3)]
        for k in variations:
            new=list(anchor);new[k]=1-new[k]
            if tuple(new) not in opts:opts.append(tuple(new))
        while len(opts)<plan["variants"]:
            new=tuple(map(int,rng.integers(0,2,6)))
            if new not in opts:opts.append(new)
        f=dest/f"games{t+1:02}.json"
        if not f.exists():write(f,batch(seeds(f"DECK-VOTE-FIT-{back}-{stake}-{t}",plan["groups"]),opts))
        rows=read(f);scores=[sum(r["win"]+.02*min(8,r["proof"]["before_ante"]) for r in rows if r["option"]==j) for j in range(len(opts))]
        zero=scores[opts.index((0,)*6)]
        for j,key in enumerate(opts):rank[key]=max(rank.get(key,-100),scores[j]-zero)
        anchor=opts[int(np.argmax(scores))];print("Consensus training",back,stake,t+1,anchor,flush=True)
    opts=[v for v in sorted(rank,key=lambda k:-rank[k]) if any(v)][:6]
    f=dest/"train-selection.json"
    if not f.exists():write(f,batch(seeds(f"DECK-VOTE-SELECT-{back}-{stake}",plan["finalist_groups"]),opts))
    rows=read(f);j=max(range(len(opts)),key=lambda j:sum(r["win"] for r in rows if r["option"]==j))
    p=dict(p,vote_rules=list(opts[j]));write(dest/"candidate01.json",p);out={};b=None
    for label,n in (("A",64),("B",80)):
        ss=seeds(f"GENERIC-HELD-{back}-{stake}-{label}",n)
        ref=dest/f"baseline-{label}.json"
        if not ref.exists():write(ref,ordinary(parent,ss))
        held=dest/f"held-{label}-1.json"
        if not held.exists():write(held,batch(ss,[opts[j]],True))
        out[label]=paired(read(held),read(ref));write(dest/"development.json",out)
        if out[label]["improved"]<=out[label]["lost"]:break
    b=out.get("B");good=bool(b and b["improved"]>b["lost"])
    write(dest/"decision.json",dict(best=1,first={"1":out["A"]},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=dest.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();train(a.back,a.stake)
