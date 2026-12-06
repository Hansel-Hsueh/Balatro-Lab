"""Select Purple joker-interaction policies with the complete inherited shop search."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from az_campaign import read, sig, summ, write
from copy_blue_select import paired
from copy_rescue import Rescue
from copy_session import OUT
from copy_synergy import SynergyModel
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_store import encode, sha


class FixedSynergy(SynergyModel):
    def encode(self, o, T=None, O=None):
        self.assignment=np.zeros(len(o.glob_f),dtype=int)
        return super().encode(o,T,O)


class FullPolicy(Rescue):
    def __init__(self,w,model,train,rng,look,*,cfg,p,net,stats):
        super().__init__(w,model,train,rng,look,cfg=cfg,p=p,net=net,stats=stats)
        self.core.hk.remove()
        self.core=FixedSynergy(model,net,p,[p["synergy"]])
        self.m=self.core


def play(m,c,p,ss,batch):
    net=Delta()
    net.restore(p["delta"])
    net.eval()
    stats={}
    rr,_=run(m,c,ss,p["w"],p["guard"],p["level"],batch,False,0,p["look"],True,
             stake=p["stake"],actor_cls=FullPolicy,actor_kw=dict(cfg=c,p=p,net=net,stats=stats),skip=True)
    return rr


def main():
    q=argparse.ArgumentParser()
    q.add_argument("--rounds",type=int,default=24)
    args=q.parse_args()
    parent=OUT/"stake-6-backbone-first/candidate12.json"
    table=OUT/"stake-6-build-values/build_table.json"
    directory=OUT/"stake-6-interactions"
    out=OUT/"stake-6-interactions-selection"
    out.mkdir(exist_ok=True)
    plan=dict(parent=sig(parent),rounds=args.rounds,checkpoints=[args.rounds//2,args.rounds],
              source=sig(__file__),panels="existing 64/80 Purple tests with full R12 planner",
              training_cohorts="same matched seeds as Blue interaction training, played at Purple")
    if (out/"plan.json").exists():assert plan==read(out/"plan.json")
    else:write(out/"plan.json",plan)
    while not table.exists():time.sleep(7)
    assert read(table)["parent"]==sig(parent)
    subprocess.run([sys.executable,"-u","copy_synergy.py","train","--p",str(parent),"--out",directory.name,
                    "--table",str(table),"--rounds",str(args.rounds)],check=True)
    m,c=deploy(read(parent))
    rr={}
    for name,label in [("A","dev"),("B","confirm")]:
        baseline=read(OUT/("stake-6-backbone-12-"+label)/"games01.json")
        ss=read(OUT/"stake-6-selection"/("panel-"+name+".json"))["seeds"]
        candidates=plan["checkpoints"] if name=="A" else [best]
        rr[name]={}
        for k in candidates:
            cp=read(directory/f"candidate{k:02}.json")
            p=dict(cp,full_synergy=sig(__file__),rescue_rollout="frozen inherited fast portfolio")
            assert cp["parent_sha256"]==read(parent)["parent_sha256"] and p["synergy_src"]==sig(ROOT/"copy_synergy.py")
            f=out/f"panel-{name}-{k}.json"
            if not f.exists():
                rows=play(m,c,p,ss,len(ss))
                write(f,rows)
                write(out/f"candidate-{k}.json",p)
                write(out/f"stats-{name}-{k}.json",summ(rows))
            else:assert sha(encode(p))==sha(encode(read(out/f"candidate-{k}.json")))
            rr[name][k]=paired(read(f),baseline)
            write(out/"development.json",rr)
            print("Purple interaction test",name,k,rr[name][k],flush=True)
        if name=="A":
            best=max(candidates,key=lambda k:rr[name][k]["wins"])
            if rr[name][best]["wins"]<=rr[name][best]["baseline"]:break
    confirmed="B" in rr and rr["B"][best]["wins"]>rr["B"][best]["baseline"]
    write(out/"decision.json",dict(best=best,confirmed=confirmed,results=rr))


if __name__=="__main__":main()
