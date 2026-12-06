"""Fine-tune the winning Checkered route with three trajectories from each training opening."""
import argparse
from collections import defaultdict
import os

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_decks import proof
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from gold_route import Route,games
from ladder_finetune import Specialist,deploy,learnmodel,optimizer_data,pack,update
from ladder_store import encode,sha,verdict
from native_visible import J


class FixedRoute(Route):
    def encode(self,o,T=None,O=None):
        self.which=np.zeros(len(o.glob_i),dtype=int)
        return super().encode(o,T,O)


class StochasticRoute(Specialist):
    def __init__(self,model,p,rng):
        self.base=model
        self.wrap=FixedRoute(model,[p["gold_route"]],set(p["missing_at_fit"]))
        self.p=p
        Actor.__init__(self,p["w"],self.wrap,True,rng)

    def __del__(self):
        pass


def collect(model,c,p,ss,key):
    n=len(ss)
    e=make_env(c,num_envs=n,seed=7730,backs=["b_checkered"],stakes=[8],endless=False,max_ante=8,
               threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss)
    a=StochasticRoute(model,p,np.random.default_rng(key))
    active=np.ones(n,bool);rows=[None]*n;traces=[[] for _ in ss];returns=np.zeros((n,4))
    missing=set(p["missing_at_fit"])
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,examples=a.act(e,active)
        moves=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6,1))
        op,cm,ds=moves[:,0].astype(np.int32),moves[:,1].astype(np.uint32),moves[:,2].astype(np.int32)
        audit={}
        for i in np.flatnonzero(active & (e.glob_f[:,0]==1) & (e.glob_f[:,29]>.5) & (e.glob_i[:,0]==1)):
            audit[i]=(e.game(int(i)),actioncode(e.ops[i,op[i]],cm[i],ds[i]))
        _,done,tr=e.step(op,cm,ds)
        assert not np.any(tr&active)
        ended={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active):
            v=last[i]
            clear=bool(v[2] and v[6]==4 and v[5]>v[0] and v[13]==v[14]+1)
            win=int(clear and v[0]==8 and v[9])
            carries=[]
            if win:
                previous,ac=audit[i];g=previous.clone();g.step(ac)
                assert g.is_terminal() and g.run_won
                owned=[x for k,x in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and x in J]
                assert len(owned)==sum(g.encode(0,False,False,False)["tok_i"][:,0]==2)
                carries=sorted(set(owned)&missing)
            gain=max(0.,min(1.,v[7]/max(1,v[3]))-min(1.,v[4]/max(1,v[3])))
            rewards=(win,.035*int(clear and v[0]<8),.002*gain*float(v[12]),.05*len(carries))
            returns[i]+=rewards
            sample=examples.get(i) if not moves[i,3] else None
            if sample is not None or any(rewards):
                traces[i].append((int(v[0]),int(v[1]),sample,rewards))
            if done[i]:
                valid=proof(v,audit.get(i));ep=ended[i]
                assert verdict(valid)==win==ep[5]==returns[i,0] and ep[1]==ss[i] and ep[2:4]==("b_checkered",8)
                assert not ep[9] and not ep[10]
                rows[i]=dict(seed=ss[i],win=win,proof=valid,ret=returns[i].tolist(),unstamped_at_win=carries)
                active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows,traces


def paired_advantages(rows,traces):
    groups=defaultdict(list)
    def utility(r):
        return r["win"]+.55*sum(r["ret"][1:])
    for r in rows:groups[r["seed"]].append(utility(r))
    data=[]
    for r,tr in zip(rows,traces):
        vv=groups[r["seed"]]
        assert len(vv)==3
        diff=utility(r)-(sum(vv)-utility(r))/2
        for x,adv,value in optimizer_data([tr],[r]):
            data.append((x,.70*adv+.30*diff,value))
    return data


def main():
    q=argparse.ArgumentParser();q.add_argument("--rounds",type=int,default=36)
    args=q.parse_args()
    source=ROOT/"runs/gold-collection/checkered-route-1"
    ranks=read(source/"decision.json")["results"]
    k=max(ranks,key=lambda k:(ranks[k]["wins"],ranks[k]["potential_carries"]))
    old=read(source/f"candidate{int(k):02}.json")
    d=ROOT/"runs/gold-collection/checkered-grouped"
    d.mkdir(exist_ok=True)
    plan=dict(parent=sha(encode(old)),code=sig(__file__),rounds=args.rounds,groups=54,replicas=3,
              points=[args.rounds//3,2*args.rounds//3,args.rounds],tag="GOLD-CHECKERED-GROUPED-DEC03")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    p=old
    last=max((int(f.stem[9:]) for f in d.glob("candidate*.json")),default=0)
    if last:p=read(d/f"candidate{last:02}.json")
    m,c,params=learnmodel(p)
    opt=torch.optim.AdamW(params.values(),lr=.00022,weight_decay=.005)
    if last:opt.load_state_dict(torch.load(d/f"optimizer{last:02}.pt",weights_only=True))
    for t in range(last,args.rounds):
        model,c=deploy(p)
        ss=[s for s in seeds(plan["tag"],54,t*54) for _ in range(3)]
        rows=[];traces=[]
        for j in (0,81):
            rr,tr=collect(model,c,p,ss[j:j+81],638921+100*t+j)
            rows.extend(rr);traces.extend(tr)
        del model
        data=paired_advantages(rows,traces)
        fit=update(m,params,opt,data,75429+t,9200)
        p=dict(p,lowrank=pack(params),gold_grouped_source=plan["code"],gold_grouped_round=t+1)
        torch.save(opt.state_dict(),d/f"optimizer{t+1:02}.pt")
        write(d/f"games{t+1:02}.json",rows);write(d/f"fit{t+1:02}.json",fit)
        write(d/f"candidate{t+1:02}.json",p)
        print("Grouped gold policy",t+1,"wins",sum(r["win"] for r in rows),"/",len(rows),flush=True)
    held={}
    for label,tag,n in [("A","CHECKERED-GOLD-CARRY-DEV-A",80),("B","CHECKERED-GOLD-GROUPED-CONFIRM",96)]:
        cohort=seeds(tag,n)
        ref=source/f"dev-{k}.json" if label=="A" else d/"baseline-B.json"
        if not ref.exists():
            model,c=deploy(old)
            write(ref,games(model,c,old,cohort,[old["gold_route"]],np.zeros(n,int),set(old["missing_at_fit"]),False))
        baseline=read(ref);held[label]={}
        for u in (plan["points"] if label=="A" else [best]):
            cfgp=read(d/f"candidate{u:02}.json");fp=d/f"held-{label}-{u}.json"
            if not fp.exists():
                model,c=deploy(cfgp)
                write(fp,games(model,c,cfgp,cohort,[cfgp["gold_route"]],np.zeros(n,int),set(cfgp["missing_at_fit"]),False))
            rr=read(fp);out=paired(rr,baseline)
            out["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rr)
            held[label][u]=out;write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda u:(held[label][u]["wins"],held[label][u]["potential_carries"]))
            if held[label][best]["wins"]<=held[label][best]["baseline"]:break
    confirmed="B" in held and held["B"][best]["wins"]>held["B"][best]["baseline"]
    write(d/"decision.json",dict(best=best,confirmed=confirmed,results=held))


if __name__=="__main__":main()
