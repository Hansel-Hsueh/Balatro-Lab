"""Use matched whole-ante continuations and an independently trained Purple value head."""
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
from az_campaign import az, read, write, sig, summ
from copy_decisions import env
from copy_portfolio import PortfolioActor
from copy_session import OUT
from copy_value import Val, credit, features
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy, obs_from
from ladder_store import encode, sha


class Horizon(PortfolioActor):
    def __init__(self,w,m,train,rng,look,*,cfg,p,net,stats):
        super().__init__(w,m,train,rng,look,p=p,net=net,stats=stats)
        self.p,self.cfg=p,cfg
        self.rollout=PortfolioActor(w,m,False,np.random.default_rng(22),0,p=p,net=net,stats={})
        self.critic=credit(m)
        self.value=Val();self.value.restore(p["stage_value"]);self.value.eval()
        self.visited={};self.events=Counter()

    def options(self,e,i,chosen,hand,dest):
        phase=int(e.glob_i[i,0]);f=e.glob_f[i];ante=round(float(f[0])*8)
        if phase not in (0,2,3):return None
        ops=e.ops[i,:e.n_ops[i]]
        kind=int(ops[chosen,0])
        if kind not in (0,1,8,9,10,11,12,13,15,16) or ops[chosen,3] or ops[chosen,6]:return None
        category=int(phase!=0)
        if self.visited.get((i,category))==ante:return None
        if phase==0:
            if not np.any(ops[:,0]==1):return None
            blinds=np.flatnonzero(e.tok_i[i,:,0]==9)
            tag=e.glob_i[i,6 if e.tok_f[i,blinds[1],2]>.5 else 5]
            if tag not in (3,4,5,6,7,12,13,14,15,16,17,18,20,21,24):return None
        elif phase==2 and (f[7]*25<5 or f[156]>2.8 and f[159]>2.2 and ante<7):
            return None
        elif phase==3:
            if not np.any(e.tok_i[i,:,0]==7):return None
        g=e.game(int(i))
        root=g.factored_to_code(int(chosen),int(hand),int(dest),0)
        if not root:return None
        candidates=[]
        for j,row in enumerate(ops):
            k,t=int(row[0]),int(row[1])
            if j==chosen or row[3] or row[6] or k not in (0,1,2,8,9,10,11,12,13,15,16):continue
            if k in (0,1,2):priority=3.
            elif k in (13,16):priority=2.0
            elif k==12:priority=1.18 if f[7]>.44 else .35
            elif k==11:priority=1.05
            else:
                gain=float(e.tok_f[i,t,26]) if t>=0 else 0.
                priority=.68+min(2.,max(-1.,gain))
                if t>=0 and e.tok_f[i,t,2]<.01:priority+=.55
            candidates.append((priority,j,k))
        choices=[(int(chosen),root)]
        families={kind}
        for _,j,k in sorted(candidates,key=lambda v:-v[0]):
            if k in families and phase!=3:continue
            cmd=g.factored_to_code(j,0,0,0)
            if cmd and not any(cmd==q[1] for q in choices):
                choices.append((j,cmd));families.add(k)
            if len(choices)>=3:break
        if len(choices)==1:return None
        self.visited[i,category]=ante
        return (i,ante,round(float(f[1])*24),choices,g)

    @torch.inference_mode()
    def evaluate(self,groups,selected,worlds,tag):
        jobs=[];values={}
        for group,((_,ante,round_id,choices,g),opts) in enumerate(zip(groups,selected)):
            for sample in range(worlds):
                base=g.clone();base.resample_hidden(f"PV-{tag}-{ante}-{round_id}-{sample}")
                for j in opts:
                    world=base.clone();ident=(group,j,sample)
                    try:world.step(choices[j][1])
                    except (ValueError,RuntimeError):
                        values[ident]=0.;continue
                    if world.is_terminal():values[ident]=float(world.run_won)
                    else:jobs.append((ident,ante,world))
        for off in range(0,len(jobs),160):
            chunk=jobs[off:off+160];n=len(chunk)
            e=env(self.cfg,n,self.p["stake"]);e.install_worlds([x[2] for x in chunk])
            start=np.array([x[1] for x in chunk]);active=np.ones(n,bool)
            for _ in range(950):
                if not active.any():break
                op,cm,ds,_=self.rollout.act(e,active)
                _,done,tr=e.step(op,cm,ds);episodes={r[0]:r for r in e.pop_episodes()}
                assert not np.any(tr & active)
                for i in np.flatnonzero(active&done):
                    row=episodes[i];assert not row[9] and not row[10]
                    values[chunk[i][0]]=float(row[5]);active[i]=False
                endpoint=active & (start<7) & (e.glob_f[:,0]*8>start) & (e.glob_i[:,0]==0)
                ix=np.flatnonzero(endpoint)
                if len(ix):
                    vec=features(self.critic,obs_from(e,ix))
                    estimate=self.value(vec).sigmoid()
                    # The real end pays 1/0. Earlier branches are all compared
                    # at the next ante's blind selection, after its intervening shop.
                    q=.08+.80*estimate[:,0]+.07*estimate[:,1]+.05*vec[:,-2]
                    for i,val in zip(ix,q.tolist()):
                        values[chunk[i][0]]=val;active[i]=False
            assert not active.any() and e.invalid_actions()==0
        self.events[tag+"_branches"]+=len(values)
        return values

    def act(self,e,active):
        op,cm,ds,gr=super().act(e,active)
        groups=[]
        for i in np.flatnonzero(active):
            entry=self.options(e,int(i),int(op[i]),int(cm[i]),int(ds[i]))
            if entry:groups.append(entry)
        if groups:
            a,b=self.p["horizon_worlds"]
            opts=[range(len(g[3])) for g in groups]
            screen=self.evaluate(groups,opts,a,"screen")
            finalists=[];choices=[]
            for i,js in enumerate(opts):
                score=lambda j:np.mean([screen[i,j,k] for k in range(a)])
                best=max(js,key=score)
                if best and score(best)-score(0)>.035:
                    finalists.append(groups[i]);choices.append((0,best))
            if finalists:
                second=self.evaluate(finalists,choices,b,"confirmation")
                for i,(entry,(_,best)) in enumerate(zip(finalists,choices)):
                    diff=np.array([second[i,best,k]-second[i,0,k] for k in range(b)])
                    if diff.mean()>.045 and diff.mean()-.45*diff.std()/np.sqrt(b)>.018:
                        slot=entry[0];j,cmd=entry[3][best]
                        op[slot],cm[slot],ds[slot]=j,0,0
                        self.events["chose_"+cmd.split()[0]]+=1
            self.events["root_decisions"]+=len(groups)
            if self.events["root_decisions"]//100>(self.events["root_decisions"]-len(groups))//100:
                print("Horizon",self.events["root_decisions"],"decisions",flush=True)
            self.stats.update(self.events)
        return op,cm,ds,gr


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--p",required=True);parser.add_argument("--value",required=True)
    parser.add_argument("--panel",required=True);parser.add_argument("--out",required=True)
    a=parser.parse_args()
    while not Path(a.value).is_file():time.sleep(6)
    p=read(a.p);value=read(a.value);assert value["stake"]==p["stake"] and value["value_code"]==sig(ROOT/"copy_value.py")
    p=dict(p,stage_value=value["blue_value"],horizon_worlds=[4,10],horizon_source=sig(__file__),
           horizon_sim=sig(az.__file__),value_sha256=sig(a.value))
    d=OUT/a.out;d.mkdir(exist_ok=False);ss=read(a.panel)["seeds"]
    write(d/"candidate.json",p);write(d/"plan.json",dict(seeds=ss,sha=sha(encode(p))))
    m,c=deploy(p);net=Delta();net.restore(p["delta"]);net.eval();stats={}
    rows,_=run(m,c,ss,p["w"],p["guard"],p["level"],len(ss),False,0,p["look"],True,stake=p["stake"],
               actor_cls=Horizon,actor_kw=dict(cfg=c,p=p,net=net,stats=stats),skip=True)
    write(d/"games01.json",rows);write(d/"summary.json",dict(**summ(rows),search=stats))
    print(summ(rows),stats,flush=True)


if __name__=="__main__":main()
