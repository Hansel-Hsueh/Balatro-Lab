"""Fork the complete cleared policy and fine-tune its backbone on the next stake.

Training waits for both the formal receipt and the game-written exact-stake win.
All learned market, tactical and low-rank parameters are retained by the child.
"""
import argparse
import os
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import Actor, ROOT, az, read, seeds, sig, summ, write
from copy_curriculum import OUT, checked, registry, src_key
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import Specialist, deploy, learnmodel, optimizer_data, pack, update
from ladder_options import NetOptions
from ladder_store import encode, sha


class InheritedMarket(NetOptions):
    def encode(self,o,T=None,O=None):
        self.which=np.zeros(len(o.glob_i),dtype=int)
        return super().encode(o,T,O)


class ChildActor(Specialist):
    def __init__(self,w,model,train,rng,look,*,config,net):
        assert train and not look
        self.base=model
        self.wrap=InheritedMarket(model,net,config,[config["option"]])
        self.p=config
        Actor.__init__(self,w,self.wrap,True,rng,look=0)


def fork(stage,n):
    freeze=stage.stage(n-1)/"frozen"
    stamp=read(freeze/"receipt.json")
    child=read(freeze/"next/parent.json")
    assert stamp["stake"]==n-1 and stamp["counts"][1]>stamp["counts"][0] and stamp["wins"]>=24
    assert child["stake"]==n and child["parent_receipt_sha256"]==sig(freeze/"receipt.json")
    raw=(freeze/"next/model").read_bytes()
    assert raw==(freeze/"model").read_bytes() and sha(raw)==child["model_sha256"]==stamp["candidate_sha256"]
    p=read(freeze/"next/model")
    return dict(p,stake=n,parent_sha256=sha(raw),parent_receipt=child["parent_receipt_sha256"],
                code=src_key(),engine=sig(az.__file__),fork_init=sha(raw))


def train(n,rounds):
    stage,_=registry()
    parent=stage.stage(n-1)/"frozen/receipt.json"
    while not parent.is_file():
        time.sleep(10)
    p=fork(stage,n)
    checked(stage,n,p)
    assert p.get("option") and p.get("rescue_worlds")
    d=OUT/f"stake-{n}-backbone-first"
    d.mkdir(exist_ok=True)
    plan=dict(parent_sha256=p["parent_sha256"],parent_receipt=p["parent_receipt"],stake=n,
              starting_parameters=sha(encode(p)),episodes_per_round=192,rounds=rounds,source=sig(__file__),
              tag=f"PLASMA-CHILD-{n}-BACKBONE-DEC03",lr=.00029,checkpoints=[rounds//2,rounds])
    if (d/"plan.json").exists():
        assert read(d/"plan.json")==plan
    else:
        write(d/"init.json",p);write(d/"plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    if last==rounds:return
    if last:p=read(d/f"candidate{last:02}.json")
    model,cfg,params=learnmodel(p)
    opt=torch.optim.AdamW(params.values(),lr=plan["lr"],weight_decay=.004)
    if last:opt.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
    net=Delta();net.restore(p["delta"]);net.eval()
    for i in range(last,rounds):
        started=time.monotonic()
        actor,cfg=deploy(p)
        rows,tr=run(actor,cfg,seeds(plan["tag"],192,i*192),p["w"],5,1,96,True,82147+i,0,False,
                    stake=n,actor_cls=ChildActor,actor_kw=dict(config=p,net=net),skip=True)
        del actor
        metrics=update(model,params,opt,optimizer_data(tr,rows),i+1700+41*n,8000)
        p=dict(p,lowrank=pack(params),child_training=dict(stake=n,round=i+1,games=(i+1)*192))
        write(d/f"games{i+1:02}.json",rows)
        write(d/f"metrics{i+1:02}.json",dict(**summ(rows),**metrics,sec=time.monotonic()-started))
        torch.save(opt.state_dict(),d/f"opt{i+1:02}.pt")
        write(d/f"candidate{i+1:02}.json",p)
        print("Inherited backbone",n,i+1,sum(r["win"] for r in rows),"/192",flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("stake",type=int,choices=[6,7,8]);q.add_argument("--rounds",type=int,default=24)
    args=q.parse_args()
    train(args.stake,args.rounds)
