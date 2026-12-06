"""Refit the action preferences shared by a qualified three-policy voting architecture."""
import argparse
import numpy as np
import torch
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from achievement_phase_policy import play
from achievement_vote import VoteActor,evaluate
from az_campaign import Actor,features,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha

ACTIVE=np.asarray([3,4,8,9,10,11,12,13,21,30,34,35,43,44,45,46,47,48,49,50,51,52,53,54,58,59])


class AdjustedModel:
    def __init__(self,model):
        self.base=model

    def __getattr__(self,name):
        return getattr(self.base,name)

    def encode(self,obs,T,O):
        cls,tok,emb,logits=self.base.encode(obs,T=T,O=O)
        delta=np.einsum("bsk,bk->bs",features(obs),self.adjustment)
        return cls,tok,emb,logits+torch.from_numpy(delta)


class AdjustedActor(Actor):
    def __init__(self,original,population,owner):
        super().__init__(original.w,AdjustedModel(original.m),False,original.rng)
        self.population=population
        self.owner=owner

    def act(self,env,active):
        selected=active & ((env.n_ops!=1)|(env.ops[:,0,2]>0)|(env.ops[:,0,6]>0))
        self.m.adjustment=self.population[self.owner.assignment[selected]]
        return super().act(env,active)


def outcomes(parent,cohort,pop):
    actor=VoteActor(parent)
    original=np.asarray(parent["w"],np.float32)
    delta=(pop-original[None]).astype(np.float32)
    actor.actors=[AdjustedActor(a,delta,actor) for a in actor.actors]
    count=len(pop);ss=[s for s in cohort for _ in range(count)]
    rules=np.tile(parent["vote_rules"],(count,1))
    return play(actor,parent,ss,rules,np.tile(np.arange(count),len(cohort)),False)


def train(back,stake):
    stage=stage_path(back,stake);old=stage/"vote-1";d=stage/"vote-tuning-1"
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    parent=read(old/"candidate.json");score=read(old/"summary.json");_,initial=check_gate(back,stake)
    assert 0<score["wins"]<24 and score["candidate_sha256"]==sha(encode(parent))
    d.mkdir(exist_ok=True)
    plan=dict(source=sig(__file__),parent=score["candidate_sha256"],initial=sha(encode(initial)),
              groups=32,rounds=10,checks=[5,10],studies=[80,96],active=ACTIVE.tolist())
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    anchor=np.asarray(parent["w"],float);w=anchor.copy()
    for t in range(plan["rounds"]):
        cp=d/f"candidate{t+1:02}.json"
        if cp.exists():w=np.array(read(cp)["w"]);continue
        rng=np.random.default_rng(66248+t)
        directions=np.linalg.qr(rng.normal(size=(len(ACTIVE),2)))[0].T*len(ACTIVE)**.5
        pop=np.tile(w,(5,1))
        pop[:,ACTIVE]=np.clip(pop[:,ACTIVE]+np.vstack((directions,-directions,0*directions[:1]))*.34,-2.25,2.25)
        cohort=seeds(f"REFIT-VOTER-{back}-{stake}-TRAIN",32,t*32)
        f=d/f"games{t+1:02}.json"
        if not f.exists():write(f,outcomes(parent,cohort,pop))
        rows=read(f);assert len(rows)==len(cohort)*len(pop)
        utility={j:{r["seed"]:r["win"]+.02*min(8,r["proof"]["before_ante"]) for r in rows if r["option"]==j} for j in range(5)}
        gains=np.array([np.mean([utility[j][s]-utility[j+2][s] for s in cohort]) for j in range(2)])
        gradient=gains@directions
        w[ACTIVE]=np.clip(w[ACTIVE]+.23*gradient/(np.linalg.norm(gradient)+.06),anchor[ACTIVE]-1.0,anchor[ACTIVE]+1.0).clip(-2.25,2.25)
        candidate=dict(parent,w=w.tolist(),initial_attempt=plan["initial"],vote_tuning=plan["source"],voting_parent=plan["parent"],fit_round=t+1)
        write(cp,candidate)
        print("Voter preference training",back,stake,t+1,len(rows),flush=True)
    held={};b=None
    for label,n in zip(("A","B"),plan["studies"]):
        ss=seeds(f"REFIT-VOTER-{back}-{stake}-STUDY-{label}",n);ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(parent,ss))
        baseline=read(ref);held[label]={}
        for k in (plan["checks"] if label=="A" else [best]):
            f=d/f"held-{label}-{k}.json";candidate=read(d/f"candidate{k:02}.json")
            assert candidate["w"]!=parent["w"]
            if not f.exists():write(f,evaluate(candidate,ss))
            held[label][k]=paired(read(f),baseline)
        write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda j:held[label][j]["wins"])
            if held[label][best]["improved"]<=held[label][best]["lost"]:break
        else:b=held[label][best]
    good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,first=held["A"],confirm=b,qualified=good))
    print("Voter preference validation",held,flush=True)
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();train(a.back,a.stake)
