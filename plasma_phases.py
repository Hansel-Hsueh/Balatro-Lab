"""Fit phase-specific switches between the existing frozen Plasma policies on full games."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from az_campaign import read,seeds,sig,write
from copy_blue_select import paired
from copy_session import OUT
from ladder_store import encode,sha

STUDY=OUT/"stake-6-phase-routing"


def experts(p):
    route=p["plasma_phases"]
    assert route["source"]==sig(__file__) and len(route["experts"])==3
    result=[]
    for item in route["experts"]:
        f=ROOT/item["file"];assert sig(f)==item["sha256"]
        other=read(f);assert other["stake"]==p["stake"] and other["parent_sha256"]==p["parent_sha256"]
        result.append(other)
    return result


def bucket(ante,combat):
    return 2*((ante>2)*1+(ante>5)*1)+(~combat if isinstance(combat,np.ndarray) else int(not combat))


class Simulator:
    def __init__(self,p,quick):
        from copy_portfolio import PortfolioActor
        from copy_rescue import Rescue
        from ladder_e import Delta
        from ladder_finetune import deploy
        self.players=[];self.quick=quick;self.look=None
        for donor in experts(p):
            m,self.cfg=deploy(donor);head=Delta();head.restore(donor["delta"]);head.eval()
            kw=dict(p=donor,net=head,stats={})
            if not quick:kw["cfg"]=self.cfg
            cls=PortfolioActor if quick else Rescue
            self.players.append(cls(donor["w"],m,False,np.random.default_rng(83),0 if quick else donor["look"],**kw))

    def set_options(self,ids):self.group=ids

    def act(self,e,active):
        select=self.maps[self.group,bucket(np.rint(e.glob_f[:,0]*8),e.glob_i[:,0]==1)]
        op,cm,ds,_=self.players[0].act(e,active&(select==0))
        for k in (1,2):
            mask=active&(select==k)
            if mask.any():
                o,c,d,_=self.players[k].act(e,mask);op[mask]=o[mask];cm[mask]=c[mask];ds[mask]=d[mask]
        return op,cm,ds,{}

    def games(self,p,cohort,maps):
        from ladder_population import roll
        self.maps=np.asarray(maps,int);ss=[s for s in cohort for _ in maps]
        assignments=np.tile(np.arange(len(maps)),len(cohort));collected=[]
        for off in range(0,len(ss),96):
            part=ss[off:off+96]
            for actor in self.players:
                if hasattr(actor,"last"):actor.last.clear();actor.after_sale.clear()
                if actor.look:actor.look.mark.clear()
            rows,_=roll(None,self.cfg,part,p["w"],9 if self.quick else p["guard"],p["level"],len(part),False,0,
                    0,not self.quick,stake=p["stake"],actor_cls=lambda *args,**kw:self,skip=True,
                    option_ids=assignments[off:off+len(part)])
            collected+=rows
        return collected

    def close(self):
        for actor in self.players:
            if actor.look:actor.look.close()


def evaluate(p,ss):
    runner=Simulator(p,False)
    try:return runner.games(p,ss,[p["plasma_phases"]["map"]])
    finally:runner.close()


class NativePhases:
    def __init__(self,p):
        from copy_play import NativePlayer
        self.players=[NativePlayer(d) for d in experts(p)]
        self.mapping=p["plasma_phases"]["map"]

    def act(self,v):
        k=self.mapping[bucket(v["ante"],v["state"]=="SELECTING_HAND")]
        return self.players[k].act(v)

    def fresh(self):
        for actor in self.players:
            actor.commit=None;actor.stone=actor.collection_done;actor.kicker_mark=None
            if actor.shop_advisor:actor.shop_advisor.pending.clear()
            if actor.rescue:actor.rescue.pending=None;actor.rescue.last=None


def train():
    STUDY.mkdir(exist_ok=True)
    first=OUT/"stake-6-backbone-first"
    files=[first/"candidate12.json",first/"init.json",OUT/"stake-6-late-paired/candidate16.json"]
    p=read(files[0]);items=[dict(file=f.relative_to(ROOT).as_posix(),sha256=sig(f)) for f in files]
    route=dict(source=sig(__file__),experts=items,map=[0]*6)
    p=dict(p,plasma_phases=route)
    plan=dict(phase=route,rounds=8,training_cohort=36,variants=8,select=100)
    pf=STUDY/"plan.json"
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    runner=Simulator(p,True);anchor=(0,)*6;rank={};rng=np.random.default_rng(94651)
    for t in range(plan["rounds"]):
        candidates=[anchor]
        if anchor!=(0,)*6:candidates.append((0,)*6)
        for delta in (0,1):
            i=2*(t%3)+delta
            for k in (0,1,2):
                w=list(anchor);w[i]=k
                if tuple(w) not in candidates:candidates.append(tuple(w))
        while len(candidates)<plan["variants"]:
            w=np.array(anchor);ix=rng.choice(6,size=int(rng.integers(2,5)),replace=False)
            w[ix]=rng.integers(0,3,len(ix));v=tuple(map(int,w))
            if v not in candidates:candidates.append(v)
        f=STUDY/f"games{t+1:02}.json"
        if not f.exists():
            write(f,runner.games(p,seeds(f"PLASMA-PHASE-TRAIN-{t}",plan["training_cohort"]),candidates))
        rows=read(f)
        scores=[sum(r["win"]+.018*min(8,r["ante"]) for r in rows if r["option"]==j) for j in range(len(candidates))]
        for j,v in enumerate(candidates):rank[v]=max(rank.get(v,-100),scores[j]-scores[0])
        anchor=candidates[int(np.argmax(scores))];print("Plasma phase training",t+1,anchor,flush=True)
    variants=[v for v in sorted(rank,key=lambda k:-rank[k]) if v!=(0,)*6][:6]
    f=STUDY/"train-selection.json"
    if not f.exists():write(f,runner.games(p,seeds("PLASMA-PHASE-SELECT",plan["select"]),variants))
    rows=read(f);best=max(range(len(variants)),key=lambda j:sum(r["win"] for r in rows if r["option"]==j))
    runner.close();candidate=dict(p,plasma_phases=dict(route,map=list(variants[best])))
    write(STUDY/"candidate01.json",candidate);out={}
    for label in ("A","B"):
        ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
        ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        held=STUDY/f"held-{label}.json"
        if not held.exists():write(held,evaluate(candidate,ss))
        out[label]=paired(read(held),read(ref));write(STUDY/"development.json",out)
        if out[label]["improved"]<=out[label]["lost"]:break
    qualified="B" in out and out["B"]["improved"]>out["B"]["lost"]
    write(STUDY/"decision.json",dict(best=1,qualified=qualified,results=out))
    print("Plasma phased validation",out,flush=True)


if __name__=="__main__":train()
