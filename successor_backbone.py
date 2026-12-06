"""Train the inherited decision network on trajectories from the newly unlocked stake."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from achievement_phase_policy import buckets
from achievement_shared import BasePolicy,examples,ordinary
from az_campaign import Actor,ROOT,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy,learnmodel,pack,update
from ladder_store import encode,sha,verdict


def validate(p):
    cfg=p["successor_backbone"]
    assert cfg["source"]==sig(__file__) and cfg["trainer"]==sig(ROOT/"achievement_shared.py")
    if "phase_choices" in p:
        from achievement_phase_policy import validate as check
        check(p)


def evaluate(p,ss):
    if "phase_choices" in p:
        from achievement_phase_policy import evaluate as route
        return route(p,ss)
    return ordinary(p,ss)


def collect(p,ss,actor,others,role,cfg):
    n=len(ss);active=np.ones(n,bool);back,stake=p["back"],p["stake"]
    e=make_env(cfg,num_envs=n,seed=41188,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,
               snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
    e.set_seeds(list(range(n)),ss);rows=[None]*n;trace=[[] for _ in ss];reward=np.zeros((n,4))
    for _ in range(1500):
        if not active.any():break
        ante=np.rint(e.glob_f[:,0]*8)
        selected=np.asarray(p["phase_choices"])[buckets(e.glob_i[:,0],ante)] if others else np.full(n,role)
        op,cm,ds,samples=actor.act(e,active&(selected==role))
        for j,frozen in others.items():
            mask=active&(selected==j)
            if mask.any():
                o,c,d,_=frozen.act(e,mask);op[mask],cm[mask],ds[mask]=o[mask],c[mask],d[mask]
        kinds=e.ops[np.arange(n),op,0];snaps={}
        for i in np.flatnonzero(active&(e.glob_f[:,0]==1)&(e.glob_f[:,29]>.5)&(kinds==6)):
            snaps[i]=(e.game(int(i)),actioncode(e.ops[i,op[i]],cm[i],ds[i]))
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
        ends={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active):
            a=last[i];clear=bool(a[2] and a[6]==4 and a[5]>a[0] and a[13]==a[14]+1)
            won=int(clear and a[0]==8 and a[9])
            gain=max(0.,min(1.,a[7]/max(1.,a[3]))-min(1.,a[4]/max(1.,a[3])))
            # Clearing the ante where the inherited policy often stalls earns small additional credit.
            rr=(won,(.05 if 3<=a[0]<=6 else .025)*int(clear and a[0]<8),.002*gain*a[12],0.)
            reward[i]+=rr
            sample=samples.get(i)
            if sample is not None or any(rr):trace[i].append((int(a[0]),int(a[1]),sample,rr))
            if done[i]:
                pr=proof(a,snaps.get(i));ep=ends[i]
                assert verdict(pr)==won==ep[5]==reward[i,0] and ep[1]==ss[i] and ep[2:4]==(back,stake)
                assert not ep[9] and not ep[10]
                rows[i]=dict(seed=ss[i],back=back,stake=stake,win=won,ret=reward[i].tolist(),proof=pr)
                active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows,trace


def train(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    _,base=check_gate(back,stake)
    assert not any(k in base for k in ("budget","market_student","vote_rules","tag_weights","round_policy","adaptive_market"))
    st=stage_path(back,stake);d=st/"next-backbone-1";d.mkdir(exist_ok=True)
    header={k:base[k] for k in ("back","stake","backbone","engine","source","parent","w")}
    header["initial_attempt"]=sha(encode(base))
    if "phase_choices" in base:
        header.update({k:base[k] for k in ("phase_experts","phase_choices","phase_source")})
        weights=[e["lowrank"] for e in base["phase_experts"]];route=base["phase_choices"]
        # Bias the choice toward the expert that handles decisions in the middle four antes.
        role=max(range(len(weights)),key=lambda k:sum(w for idx,w in enumerate([1,1,4,4,2,2]) if route[idx]==k))
    else:weights=[base.get("lowrank","")];role=0
    plan=dict(parent=header["initial_attempt"],source=sig(__file__),trainer=sig(ROOT/"achievement_shared.py"),
              trainable_expert=role,rounds=24,opening_groups=40,copies=3,checks=[12,24])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    if last:
        prior=read(d/f"candidate{last:02}.json")
        current=prior["phase_experts"][role]["lowrank"] if "phase_choices" in base else prior["lowrank"]
    else:current=weights[role]
    net,cfg,params=learnmodel(dict(lowrank=current));opt=torch.optim.AdamW(params.values(),lr=.00015,weight_decay=.008)
    if last:opt.load_state_dict(torch.load(d/f"optimizer{last:02}.pt",weights_only=True))
    others={}
    for j,w in enumerate(weights):
        if j!=role and j in base.get("phase_choices",[]):
            m,_=deploy(dict(lowrank=w));others[j]=Actor(base["w"],m,False,np.random.default_rng(123))
    for t in range(last,plan["rounds"]):
        model,_=deploy(dict(lowrank=current))
        ss=[s for s in seeds(f"NEXT-BACKBONE-{back}-{stake}",40,40*t) for _ in range(3)]
        rr=[];data=[]
        for off in (0,60):
            actor=BasePolicy(model,base,82313+t*100+off)
            rows,traces=collect(base,ss[off:off+60],actor,others,role,cfg)
            rr+=rows;data+=examples(rows,traces)
        stats=update(net,params,opt,data,11711+t,6400);current=pack(params);p=dict(header)
        p["successor_backbone"]=dict(source=plan["source"],trainer=plan["trainer"],expert=role,round=t+1)
        if "phase_choices" in base:
            e=list(base["phase_experts"]);e[role]=dict(lowrank=current,weight_digest=sha(current.encode()));p["phase_experts"]=e
        else:p["lowrank"]=current
        write(d/f"games{t+1:02}.json",rr);write(d/f"fit{t+1:02}.json",stats)
        torch.save(opt.state_dict(),d/f"optimizer{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("New stake backbone",back,stake,t+1,len(rr),flush=True)
    out={};conf=None
    for label,n in (("A",64),("B",80)):
        ss=seeds(f"NEXT-BACKBONE-CHECK-{back}-{stake}-{label}",n)
        ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(base,ss))
        base_rows=read(ref);out[label]={}
        for t in (plan["checks"] if label=="A" else [best]):
            fp=d/f"held-{label}-{t}.json"
            if not fp.exists():write(fp,evaluate(read(d/f"candidate{t:02}.json"),ss))
            out[label][t]=paired(read(fp),base_rows)
        write(d/"development.json",out)
        if label=="A":
            best=max(out[label],key=lambda k:out[label][k]["wins"])
            if out[label][best]["wins"]<=out[label][best]["baseline"]:break
        else:conf=out[label][best]
    good=bool(conf and conf["improved"]>conf["lost"])
    write(d/"decision.json",dict(best=best,first=out["A"],confirm=conf,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int);a=q.parse_args()
    train(a.back,a.stake)
