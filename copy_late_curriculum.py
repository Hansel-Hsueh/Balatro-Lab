"""Interleave fresh Purple games with matched continuations from naturally reached late antes.

Intermediate starts are training data only. Hidden deals are independently resampled;
the actual formal and native inventories are never read by this trainer.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import actioncode,az,read,write,seeds,sig,summ
from achievement_decks import proof
from copy_decisions import env
from copy_next_stake import ChildActor
from copy_session import OUT
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy,learnmodel,optimizer_data,pack,update
from ladder_store import encode,sha,verdict


class Collect(ChildActor):
    def __init__(self,*args,cases,**kwargs):
        super().__init__(*args,**kwargs)
        self.cases=cases;self.slots=set();self.buckets=Counter()

    def act(self,e,active):
        op,cm,ds,grad=super().act(e,active)
        if len(self.cases)>=48:return op,cm,ds,grad
        for ix in self.rng.permutation(np.flatnonzero(active)):
            i=int(ix);ante=round(float(e.glob_f[i,0])*8);phase=int(e.glob_i[i,0])
            if ante<4 or phase not in (0,2,3) or (i,ante) in self.slots:continue
            bucket=0 if ante<=5 else 1 if ante<=7 else 2
            if self.buckets[bucket]>=(20,20,8)[bucket] or self.rng.random()>.19:continue
            self.slots.add((i,ante));self.buckets[bucket]+=1
            self.cases.append((e.game(i),i,ante,phase))
            if len(self.cases)==48:break
        return op,cm,ds,grad


def branches(m,c,p,net,cases,round_id):
    jobs=[]
    for j,(root,slot,ante,phase) in enumerate(cases):
        for k in range(2):
            base=root.clone()
            base.resample_hidden(f"LATE{round_id}-{j}-{k}")
            for replica in range(2):
                jobs.append((j,k,replica,base.clone()))
    rows=[];traces=[]
    for off in range(0,len(jobs),96):
        group=jobs[off:off+96];n=len(group)
        e=env(c,n,p["stake"]);e.install_worlds([job[3] for job in group])
        active=np.ones(n,bool);ret=np.zeros((n,4));trace=[[] for _ in group];out=[None]*n
        actor=ChildActor(p["w"],m,True,np.random.default_rng(79134+round_id*17+off),0,config=p,net=net)
        for _ in range(1250):
            if not active.any():break
            op,cm,ds,extra=actor.act(e,active)
            choices=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),5,1))
            op=choices[:,0].astype(np.int32);cm=choices[:,1].astype(np.uint32);ds=choices[:,2].astype(np.int32)
            selected=e.ops[np.arange(n),op];snap={}
            for i in np.flatnonzero(active&(e.glob_f[:,0]==1.)&(e.glob_f[:,29]>.5)&(selected[:,0]==6)):
                snap[i]=(e.game(int(i)),actioncode(selected[i],cm[i],ds[i]))
            _,done,tr=e.step(op,cm,ds);end={r[0]:r for r in e.pop_episodes()};audit=e.audit_last()
            assert not np.any(active&tr)
            for i in np.flatnonzero(active):
                a=audit[i];clear=a[2] and a[6]==4 and a[13]==a[14]+1 and a[5]>a[0]
                won=float(bool(a[9] and clear and a[0]==8))
                ratio=max(0.,min(1.,a[7]/max(1,a[3]))-min(1.,a[4]/max(1,a[3])))
                reward=(won,.04*float(bool(clear and a[0]<8)),.003*ratio*float(a[12]),0.)
                ret[i]+=reward
                x=extra.get(i) if not choices[i,3] else None
                if x is not None or any(reward):trace[i].append((int(a[0]),int(a[1]),x,reward))
                if done[i]:
                    terminal=proof(a,snap.get(i));valid=verdict(terminal)
                    assert valid==end[i][5]==ret[i,0] and not end[i][9] and not end[i][10]
                    j,k,replica,_=group[i]
                    out[i]=dict(case=j,world=k,replica=replica,win=valid,ret=ret[i].tolist(),proof=terminal)
                    active[i]=False
        assert not active.any() and e.invalid_actions()==0
        rows.extend(out);traces.extend(trace)
    return rows,traces


def balanced_data(full_rows,full_trace,paired,paired_trace,rng):
    all_full=optimizer_data(full_trace,full_rows)
    other={(r["case"],r["world"],r["replica"]):r["win"]+.35*sum(r["ret"][1:]) for r in paired}
    all_late=[]
    for r,tr in zip(paired,paired_trace):
        ident=(r["case"],r["world"])
        difference=other[*ident,r["replica"]]-other[*ident,1-r["replica"]]
        for x,adv,value in optimizer_data([tr],[r]):
            all_late.append((x,.74*adv+.26*difference,value))
    def sample(values,n):
        return [values[i] for i in rng.permutation(len(values))[:n]]
    return sample(all_full,5000)+sample(all_late,5000)


def main():
    q=argparse.ArgumentParser()
    q.add_argument("--p",required=True);q.add_argument("--out",required=True)
    q.add_argument("--rounds",type=int,default=32);a=q.parse_args()
    p=read(a.p);stake=p["stake"];assert stake>=6 and p.get("rescue_worlds")
    d=OUT/a.out;d.mkdir(exist_ok=True)
    tag=f"PURPLE-LATE-DEC03-{a.out}"
    plan=dict(parent=sha(encode(p)),full_games_per_round=128,max_cases=48,worlds_per_case=2,
              replicas_per_world=2,rounds=a.rounds,dev_checkpoints=[a.rounds//2,a.rounds],
              game_split="fresh complete runs plus independently resampled training continuations",
              source=sig(__file__),training_engine=sig(az.__file__),tag=tag)
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    if last==a.rounds:return
    if last:p=read(d/f"candidate{last:02}.json")
    m,c,params=learnmodel(p);opt=torch.optim.AdamW(params.values(),lr=.00022,weight_decay=.005)
    if last:opt.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
    net=Delta();net.restore(p["delta"]);net.eval()
    for i in range(last,a.rounds):
        start=time.monotonic();deployed,c=deploy(p);cases=[];ss=seeds(tag,128,i*128)
        full,tr=run(deployed,c,ss,p["w"],5,p["level"],128,True,18109+i,0,False,stake=stake,
                    actor_cls=Collect,actor_kw=dict(config=p,net=net,cases=cases),skip=True)
        assert cases
        paired,ptr=branches(deployed,c,p,net,cases,i);del deployed
        data=balanced_data(full,tr,paired,ptr,np.random.default_rng(72001+i))
        stats=update(m,params,opt,data,6500+i,10000)
        p=dict(p,lowrank=pack(params),late_training=dict(run=a.out,round=i+1,full=(i+1)*128))
        write(d/f"games{i+1:02}.json",full)
        write(d/f"cases{i+1:02}.json",[dict(training_seed=ss[slot],ante=ante,phase=phase) for _,slot,ante,phase in cases])
        write(d/f"branches{i+1:02}.json",paired)
        write(d/f"metrics{i+1:02}.json",dict(**summ(full),**stats,continuations=len(paired),
                                             branch_wins=sum(r["win"] for r in paired),sec=time.monotonic()-start))
        torch.save(opt.state_dict(),d/f"opt{i+1:02}.pt");write(d/f"candidate{i+1:02}.json",p)
        print("Late curriculum",stake,i+1,len(full),"new runs",len(paired),"continuations",flush=True)


if __name__=="__main__":main()
