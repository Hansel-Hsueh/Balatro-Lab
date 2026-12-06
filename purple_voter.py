"""Train the leading member of the actual voting policy while its other two voters stay fixed."""
from pathlib import Path
import sys
import numpy as np
import torch
from achievement_decks import check_gate,inventory,proof,stage_path
from achievement_gate import certified
from achievement_phase_policy import buckets
from achievement_shared import BasePolicy,examples
from achievement_vote import evaluate,validate
from az_campaign import ROOT,Actor,actioncode,make_env,read,seeds,sig,write
from blue_benchmark import behavior
from copy_blue_select import paired
from ladder_finetune import deploy,learnmodel,pack,update
from ladder_store import encode,sha,verdict


def reference(st):
    options=[]
    for f in [st/"summary.json",*st.glob("*/summary.json")]:
        cp=f.parent/"candidate.json"
        if not f.is_file() or not cp.exists():continue
        p=read(cp);s=read(f)
        if not p.get("vote_rules") or any(k in p for k in ("purple_farm","purple_first_tag","purple_planets","blue_value","blue_draw","blue_trade","blue_opening")):continue
        if s.get("replayed")==40:options.append((s["wins"],str(cp),cp))
    return max(options)[-1] if options else None


def collect(model,c,p,others,seeds_in,rnd):
    n=len(seeds_in);back,stake=p["back"],p["stake"]
    env=make_env(c,num_envs=n,seed=66481,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=3,
                 snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
    env.set_seeds(list(range(n)),seeds_in)
    actor=BasePolicy(model,p,rnd);active=np.ones(n,bool);returns=np.zeros((n,4))
    rows=[None]*n;traces=[[] for _ in range(n)];overrides=0;votes=0
    rules=np.asarray(p["vote_rules"],bool)
    for _ in range(1600):
        if not active.any():break
        op,cm,ds,samples=actor.act(env,active)
        regimes=buckets(env.glob_i[:,0],np.rint(env.glob_f[:,0]*8))
        enabled=active&rules[regimes]&((env.n_ops!=1)|(env.ops[:,0,2]>0)|(env.ops[:,0,6]>0))
        if enabled.any():
            second,third=[a.act(env,enabled) for a in others]
            for i in np.flatnonzero(enabled):
                o,cards,d=(a[i] for a in second[:3]);u,mask,to=(a[i] for a in third[:3])
                cmd=actioncode(env.ops[i,o],cards,d)
                if cmd==actioncode(env.ops[i,u],mask,to):
                    votes+=1;overrides+=cmd!=actioncode(env.ops[i,op[i]],cm[i],ds[i])
                    samples.pop(i,None)
                    op[i],cm[i],ds[i]=o,cards,d
        current=env.ops[np.arange(n),op,0];snap={}
        for i in np.flatnonzero(active&(env.glob_f[:,0]==1)&(env.glob_f[:,29]>.5)&(current==6)):
            snap[i]=(env.game(int(i)),actioncode(env.ops[i,op[i]],cm[i],ds[i]))
        _,done,tr=env.step(op,cm,ds);assert not np.any(tr&active)
        eps={ep[0]:ep for ep in env.pop_episodes()};last=env.audit_last()
        for i in np.flatnonzero(active):
            a=last[i];clear=bool(a[2] and a[6]==4 and a[5]>a[0] and a[13]==a[14]+1)
            win=int(a[9] and clear and a[0]==8)
            diff=np.clip(a[7]/max(1,a[3]),0,1)-np.clip(a[4]/max(1,a[3]),0,1)
            reward=(win,.025*int(clear and a[0]<8),.001*int(a[12])*max(0,diff),0.)
            returns[i]+=reward;sample=samples.get(i)
            if sample is not None or any(reward):traces[i].append((int(a[0]),int(a[1]),sample,reward))
            if done[i]:
                pr=proof(a,snap.get(i));ep=eps[i]
                assert verdict(pr)==win==ep[5]==returns[i,0] and ep[1]==seeds_in[i] and ep[2:4]==(back,stake) and not ep[9] and not ep[10]
                rows[i]=dict(seed=seeds_in[i],back=back,stake=stake,win=win,proof=pr,ret=returns[i].tolist())
                active[i]=False
    assert not active.any() and env.invalid_actions()==0
    return rows,traces,dict(consensus=votes,overridden=overrides)


def verified(d):
    plan=read(d/"plan.json");decision=read(d/"decision.json");k=decision["best"]
    p=read(d/f"candidate{k:02}.json");src=ROOT/plan["parent"];base=read(src)
    assert sig(src)==plan["parent_hash"] and plan["source"]==sig(__file__)
    assert p["phase_experts"][0]!=base["phase_experts"][0] and p["phase_experts"][1:]==base["phase_experts"][1:]
    assert p["vote_rules"]==base["vote_rules"] and p["w"]==base["w"]
    validate(p)
    assert all(behavior(read(q.parent/"candidate.json"))!=behavior(p) for q in d.parent.rglob("protocol.json")
               if q.parent!=d and (q.parent/"candidate.json").is_file())
    used=set();count=0
    for f in d.glob("games[0-9]*.json"):
        rows=read(f);used.update(r["seed"] for r in rows);count+=len(rows)
    assert count==plan["rounds"]*24*3 and len(used)==24*plan["rounds"]
    a=decision["first"][str(k)];b=decision["confirm"];changed=0
    for label,n,result in (("A",64,a),("B",80,b)):
        rr=read(d/f"held-{label}-{k}.json");ref=read(d/f"baseline-{label}.json")
        cohort=set(seeds(plan["tag"]+"-HELD-"+label,n));assert cohort=={r["seed"] for r in rr} and not cohort&used
        used.update(cohort);assert paired(rr,ref)==result
        old={r["seed"]:r["tape"] for r in ref};changed+=sum(r["tape"]!=old[r["seed"]] for r in rr)
    positive=all(r["improved"]>r["lost"] for r in (a,b))
    absolute=all(5*r["wins"]>=3*r["n"] for r in (a,b))
    return changed>=8 and (positive or absolute)


def train(back,stake,g):
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);_,initial=check_gate(back,stake);d=st/f"purple-voter-{g:03}";d.mkdir(exist_ok=True)
    pf=d/"plan.json"
    if not pf.exists():
        src=reference(st);opt=None
        if g>1:
            prev=d.with_name(f"purple-voter-{g-1:03}");old=read(prev/"decision.json");k=old["best"]
            if old["first"][str(k)]["wins"]>=old["first"][str(k)]["baseline"]:
                src=prev/f"candidate{k:02}.json";opt=prev/f"opt{k:02}.pt"
        assert src is not None
        plan=dict(source=sig(__file__),parent=src.relative_to(ROOT).as_posix(),parent_hash=sig(src),
                  optimizer=opt.relative_to(ROOT).as_posix() if opt else None,optimizer_hash=sig(opt) if opt else None,
                  rounds=12,checks=[6,12],tag=f"PURPLE-VOTER-GRADIENT-{back}-{stake}-{g}",validations=[64,80],
                  rule="two independent positive paired panels or >=60% on both, with at least 8 altered complete trajectories")
        write(pf,plan)
    plan=read(pf);src=ROOT/plan["parent"];assert sig(src)==plan["parent_hash"] and plan["source"]==sig(__file__)
    parent=read(src);validate(parent);last=max((int(f.stem[9:]) for f in d.glob("candidate[0-9]*.json")),default=0)
    if last<plan["rounds"]:
        p=read(d/f"candidate{last:02}.json") if last else parent
        learned=dict(p,lowrank=p["phase_experts"][0]["lowrank"])
        net,cfg,params=learnmodel(learned);opt=torch.optim.AdamW(params.values(),lr=.00018,weight_decay=.006)
        if last:opt.load_state_dict(torch.load(d/f"opt{last:02}.pt",weights_only=True))
        elif plan["optimizer"]:
            path=ROOT/plan["optimizer"];assert sig(path)==plan["optimizer_hash"];opt.load_state_dict(torch.load(path,weights_only=True))
        others=[]
        for spec in parent["phase_experts"][1:]:
            model,_=deploy(dict(parent,lowrank=spec["lowrank"]));others.append(Actor(parent["w"],model,False,np.random.default_rng(71)))
        for t in range(last,plan["rounds"]):
            if max(inventory()[back],default=0)+1!=stake:return
            model,c=deploy(dict(parent,lowrank=p["phase_experts"][0]["lowrank"]))
            ss=seeds(plan["tag"]+"-TRAIN",24,t*24)
            rows,tr,stats=collect(model,c,p,others,[s for s in ss for _ in range(3)],g*9100+t);del model
            data=examples(rows,tr);assert data
            metrics=update(net,params,opt,data,81141+g*250+t,5000);low=pack(params)
            experts=[dict(lowrank=low,weight_digest=sha(low.encode())),*parent["phase_experts"][1:]]
            p=dict(parent,phase_experts=experts,initial_attempt=sha(encode(initial)),purple_voter=dict(source=sig(__file__),generation=g,round=t+1))
            write(d/f"games{t+1:02}.json",rows);write(d/f"metrics{t+1:02}.json",dict(metrics=metrics,**stats))
            torch.save(opt.state_dict(),d/f"opt{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
            print(back,stake,g,"voter learning",t+1,len(rows),stats,flush=True)
        del net,others
    scores={}
    for k in plan["checks"]:
        fp=d/f"train-select-{k}.json"
        if not fp.exists():write(fp,evaluate(read(d/f"candidate{k:02}.json"),seeds(plan["tag"]+"-SELECT",48)))
        scores[k]=sum(r["win"]+.005*r["proof"]["before_ante"] for r in read(fp))
    k=max(scores,key=scores.get);p=read(d/f"candidate{k:02}.json");results={};changed=0
    for label,n in zip(("A","B"),plan["validations"]):
        ss=seeds(plan["tag"]+"-HELD-"+label,n);b=d/f"baseline-{label}.json";f=d/f"held-{label}-{k}.json"
        if not b.exists():write(b,evaluate(parent,ss))
        if not f.exists():write(f,evaluate(p,ss))
        rr=read(f);refs=read(b);res=paired(rr,refs);results[label]=res
        tapes={r["seed"]:r["tape"] for r in refs};changed+=sum(r["tape"]!=tapes[r["seed"]] for r in rr)
        write(d/"development.json",results)
        if res["improved"]<=res["lost"] and res["wins"]*5<3*n:break
    passed=len(results)==2 and changed>=8 and (all(r["improved"]>r["lost"] for r in results.values()) or all(5*r["wins"]>=3*r["n"] for r in results.values()))
    write(d/"decision.json",dict(best=k,qualified=passed,first={str(k):results["A"]},confirm=results.get("B"),changed=changed))
    if passed and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d);qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
