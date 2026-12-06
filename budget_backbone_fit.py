"""Fine-tune a higher-stake backbone under exactly the shop and blind decisions inherited from its win."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_budget import BudgetModel
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from achievement_shared import examples
from az_campaign import Actor,ROOT,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from economic_transfer import evaluate
from ladder_finetune import Specialist,deploy,learnmodel,pack,update
from ladder_store import encode,sha,verdict


class FixedBudget(BudgetModel):
    def encode(self,obs,T=None,O=None):
        self.which=np.zeros(len(obs.glob_i),int)
        return super().encode(obs,T,O)


class Learner(Specialist):
    def __init__(self,model,p,key):
        self.base=model;self.wrap=FixedBudget(model,[p["budget"]]);self.p=p
        Actor.__init__(self,p["w"],self.wrap,True,np.random.default_rng(key))

    def __del__(self):
        pass


def collect(model,c,p,cohort,key):
    back,stake=p["back"],p["stake"];n=len(cohort)
    env=make_env(c,num_envs=n,seed=81284,backs=[back],stakes=[stake],endless=False,max_ante=8,
                 threads=4,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    env.set_seeds(list(range(n)),cohort)
    learner=Learner(model,p,key);active=np.ones(n,bool);ret=np.zeros((n,4))
    rows=[None]*n;traces=[[] for _ in cohort]
    for _ in range(1500):
        if not active.any():break
        op,cm,ds,samples=learner.act(env,active)
        moves=np.asarray(env.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6,1))
        op,cm,ds=moves[:,0].astype(np.int32),moves[:,1].astype(np.uint32),moves[:,2].astype(np.int32)
        audit={}
        for i in np.flatnonzero(active&(env.glob_f[:,0]==1)&(env.glob_f[:,29]>.5)&(env.glob_i[:,0]==1)):
            audit[i]=(env.game(int(i)),actioncode(env.ops[i,op[i]],cm[i],ds[i]))
        _,done,tr=env.step(op,cm,ds);assert not np.any(tr&active)
        ends={r[0]:r for r in env.pop_episodes()};last=env.audit_last()
        for i in np.flatnonzero(active):
            a=last[i];clear=bool(a[2] and a[6]==4 and a[5]>a[0] and a[13]==a[14]+1)
            win=int(a[0]==8 and clear and a[9])
            improvement=max(0.,min(1.,a[7]/max(1.,a[3]))-min(1.,a[4]/max(1.,a[3])))
            reward=(win,.035*int(clear and a[0]<8),.002*float(a[12])*improvement,0.)
            ret[i]+=reward
            sample=samples.get(i) if not moves[i,3] else None
            if sample is not None or any(reward):traces[i].append((int(a[0]),int(a[1]),sample,reward))
            if done[i]:
                term=proof(a,audit.get(i));ep=ends[i]
                assert ep[1]==cohort[i] and ep[2:4]==(back,stake) and ep[5]==verdict(term)==ret[i,0]==win and not ep[9] and not ep[10]
                rows[i]=dict(seed=cohort[i],back=back,stake=stake,win=win,proof=term,ret=ret[i].tolist())
                active[i]=False
    assert not active.any() and env.invalid_actions()==0
    return rows,traces


def train(back,stake):
    stage=stage_path(back,stake)
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    score,base=check_gate(back,stake);assert score<24 and "economic_transfer" in base and "parent_native" in base
    previous=read(stage_path(back,stake-1)/"native-win.json")
    assert previous["candidate_sha256"]==base["parent"] and previous["exact_stake_counts"][1]>previous["exact_stake_counts"][0]
    d=stage/"econ-transfer-backbone";d.mkdir(exist_ok=True)
    plan=dict(parent=sha(encode(base)),native_parent=base["parent_native"],source=sig(__file__),rounds=20,
              openings=48,replicas=3,checks=[10,20],dev_games=[80,96],guard_training=6,guard_eval=base["guard"])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    p=read(d/f"candidate{last:02}.json") if last else base
    net,c,params=learnmodel(p);opt=torch.optim.AdamW(params.values(),lr=.00015,weight_decay=.006)
    if last:opt.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
    for t in range(last,plan["rounds"]):
        deployed,c=deploy(p)
        ss=[s for s in seeds(f"ECON-PARENT-BACKBONE-TRAIN-{back}-{stake}",48,t*48) for _ in range(3)]
        rows=[];data=[]
        for offset in (0,72):
            rr,tr=collect(deployed,c,p,ss[offset:offset+72],88327+t*100+offset)
            rows.extend(rr);data.extend(examples(rr,tr))
        del deployed
        metrics=update(net,params,opt,data,23781+t,6400)
        p=dict(base,lowrank=pack(params),initial_attempt=plan["parent"],spend_backbone_source=plan["source"],spend_round=t+1)
        write(d/f"games{t+1:02}.json",rows);write(d/f"fit{t+1:02}.json",metrics)
        torch.save(opt.state_dict(),d/f"opt{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("Economic parent policy gradient",back,stake,t+1,len(rows),flush=True)
    held={};confirm=None
    for label,n in zip(("A","B"),plan["dev_games"]):
        ss=seeds(f"ECON-PARENT-BACKBONE-HELD-{back}-{stake}-{label}",n)
        ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(base,ss))
        held[label]={}
        for k in (plan["checks"] if label=="A" else [best]):
            fp=d/f"held-{label}-{k}.json"
            if not fp.exists():write(fp,evaluate(read(d/f"candidate{k:02}.json"),ss))
            held[label][k]=paired(read(fp),read(ref))
        write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda j:held[label][j]["wins"])
            if held[label][best]["wins"]<=held[label][best]["baseline"]:break
        else:confirm=held["B"][best]
    passed=bool(confirm and confirm["wins"]>confirm["baseline"])
    write(d/"decision.json",dict(best=best,first=held["A"],confirm=confirm,qualified=passed))
    print("Paired economic backbone validation",held,flush=True)
    if passed and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();train(a.back,a.stake)
