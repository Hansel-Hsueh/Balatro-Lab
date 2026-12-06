"""Learn when to switch combat and economy policies trained on Checkered Gold Stake."""
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_phase_policy import buckets
from az_campaign import Actor,ROOT,read,seeds,sig,write
from copy_blue_select import paired
from gold_refine import FixedRoute
from gold_route import games as reference_games
from ladder_finetune import deploy
from ladder_store import encode,sha
from market_assess import regular_games

LAB=ROOT/"runs/gold-collection"
OUT=LAB/"checkered-phase-policies"
FILES=[LAB/"checkered-route-1/candidate08.json",LAB/"checkered-grouped/candidate12.json",LAB/"checkered-grouped/candidate36.json"]


def donors(p):
    info=p["gold_phases"];assert info["source"]==sig(__file__) and len(info["schedule"])==6
    assert set(info["schedule"])<={0,1,2} and len(info["files"])==3
    result=[]
    for item in info["files"]:
        f=ROOT/item["file"];assert sig(f)==item["sha256"]
        v=read(f);assert v["stake"]==8 and v["back"]=="b_checkered" and v["engine"]==p["engine"]
        result.append(v)
    return result


class Alternatives:
    def __init__(self,p):
        variants=donors(p);self.players=[]
        for other in variants[1:]:
            model,_=deploy(other)
            wrapped=FixedRoute(model,[other["gold_route"]],set(other["missing_at_fit"]))
            self.players.append(Actor(other["w"],wrapped,False,np.random.default_rng(412)))
        self.guard=p["guard"];self.stats={"checked":0,"changed":0}

    def apply(self,e,active,op,cm,ds,back,stake):
        assert (back,stake)==("b_checkered",8)
        choice=self.maps[self.assign,buckets(e.glob_i[:,0],np.rint(e.glob_f[:,0]*8))]
        eligible=active&(choice>0)&((e.n_ops!=1)|(e.ops[:,0,2]>0)|(e.ops[:,0,6]>0))
        if not eligible.any():return
        oo=op.copy();cc=cm.copy();dd=ds.copy()
        for j,actor in enumerate(self.players,1):
            chosen=eligible&(choice==j)
            if chosen.any():
                o,c,d,_=actor.act(e,chosen);oo[chosen],cc[chosen],dd[chosen]=o[chosen],c[chosen],d[chosen]
        moves=np.asarray(e.guard_moves(oo.tolist(),cc.tolist(),dd.tolist(),self.worlds,1))
        changes=eligible&((op!=moves[:,0])|(cm!=moves[:,1])|(ds!=moves[:,2]))
        self.stats["checked"]+=int(eligible.sum());self.stats["changed"]+=int(changes.sum())
        op[eligible],cm[eligible],ds[eligible]=moves[eligible,0],moves[eligible,1],moves[eligible,2]

    def play(self,p,ss,maps,quick):
        self.maps=np.array(maps,int);self.worlds=6 if quick else self.guard
        cohort=[s for s in ss for _ in maps];ids=np.tile(np.arange(len(maps)),len(ss));out=[]
        for off in range(0,len(cohort),112):
            self.assign=ids[off:off+112]
            rows,_=regular_games(p,cohort[off:off+112],quick=quick,after_guard=self)
            for r,k in zip(rows,self.assign):
                r["option"]=int(k)
                if quick:r.pop("tape")
            out+=rows
        return out


def evaluate(p,ss):
    return Alternatives(p).play(p,ss,[p["gold_phases"]["schedule"]],False)


class NativeGoldPhases:
    def __init__(self,p):
        from achievement_native import DeckPlayer
        self.players=[DeckPlayer(d) for d in donors(p)];self.schedule=p["gold_phases"]["schedule"]

    def act(self,v):
        k=2*(int(v["ante"]>2)+int(v["ante"]>5))+int(v["state"]!="SELECTING_HAND")
        return self.players[self.schedule[k]].act(v)


def train():
    OUT.mkdir(exist_ok=True)
    base=read(FILES[0]);info=dict(source=sig(__file__),schedule=[0]*6,
                            files=[dict(file=f.relative_to(ROOT).as_posix(),sha256=sig(f)) for f in FILES])
    p=dict(base,gold_phases=info);sim=Alternatives(p)
    plan=dict(parent=sha(encode(base)),code=info["source"],experts=info["files"],rounds=6,variants=7,groups=32,selection=96)
    f=OUT/"plan.json"
    if f.exists():assert read(f)==plan
    else:write(f,plan)
    anchor=(0,)*6;top={};rng=np.random.default_rng(121073)
    for t in range(plan["rounds"]):
        opts=[anchor]
        if any(anchor):opts.append((0,)*6)
        for slot in (2*(t%3),2*(t%3)+1):
            for k in range(3):
                v=list(anchor);v[slot]=k
                if tuple(v) not in opts:opts.append(tuple(v))
        while len(opts)<plan["variants"]:
            v=np.array(anchor);changed=rng.choice(6,3,replace=False);v[changed]=rng.integers(0,3,3)
            key=tuple(map(int,v))
            if key not in opts:opts.append(key)
        f=OUT/f"games{t+1:02}.json"
        if not f.exists():write(f,sim.play(p,seeds(f"GOLD-PHASE-TRAIN-{t}",plan["groups"]),opts,True))
        rows=read(f)
        scores=[sum(r["win"]+.009*len(r["unstamped_at_win"])+.015*min(8,r["proof"]["before_ante"])
                    for r in rows if r["option"]==j) for j in range(len(opts))]
        baseline=scores[opts.index((0,)*6)]
        for j,key in enumerate(opts):top[key]=max(top.get(key,-100),scores[j]-baseline)
        anchor=opts[int(np.argmax(scores))];print("Gold phase training",t+1,anchor,flush=True)
    opts=[v for v in sorted(top,key=lambda x:-top[x]) if any(v)][:6]
    f=OUT/"train-selection.json"
    if not f.exists():write(f,sim.play(p,seeds("GOLD-PHASE-SELECTION",plan["selection"]),opts,True))
    rows=read(f);j=max(range(len(opts)),key=lambda k:(sum(r["win"] for r in rows if r["option"]==k),
                         sum(len(r["unstamped_at_win"]) for r in rows if r["option"]==k)))
    p=dict(p,gold_phases=dict(info,schedule=list(opts[j])));write(OUT/"candidate01.json",p)
    out={};m,c=deploy(base)
    for label,n in (("A",80),("B",96)):
        ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "GOLD-PHASE-CHECK-B",n)
        ref=LAB/"checkered-route-1/dev-8.json" if label=="A" else OUT/"parent-B.json"
        if not ref.exists():write(ref,reference_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        f=OUT/f"held-{label}.json"
        if not f.exists():write(f,sim.play(p,ss,[opts[j]],False))
        rr=read(f);out[label]=paired(rr,read(ref))
        out[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rr)
        write(OUT/"development.json",out)
        if out[label]["improved"]<=out[label]["lost"]:break
    positive="B" in out and out["B"]["improved"]>out["B"]["lost"]
    write(OUT/"decision.json",dict(best=1,qualified=positive,results=out))
    print("Gold phase validation",out,flush=True)


if __name__=="__main__":train()
