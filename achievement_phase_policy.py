"""Learn where to use each trained ordinary-deck policy over the course of a run."""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,episodes,proof,stage_path
from az_campaign import Actor,ROOT,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict


def buckets(phase,ante):
    interval=(ante>2).astype(int)+(ante>5).astype(int)
    return 2*interval+(phase!=1)


def validate(p):
    assert p["phase_source"]==sig(__file__)
    assert len(p["phase_experts"])==3 and len(p["phase_choices"])==6
    assert all(0<=j<3 for j in p["phase_choices"])
    for expert in p["phase_experts"]:
        assert sha(expert["lowrank"].encode())==expert["weight_digest"]


class RoutedActor:
    def __init__(self,p,population=None,assignment=None):
        validate(p)
        self.actors=[]
        self.design=np.asarray(population if population is not None else [p["phase_choices"]],int)
        self.assignment=assignment
        for expert in p["phase_experts"]:
            model,self.cfg=deploy(dict(p,lowrank=expert["lowrank"]))
            self.actors.append(Actor(p["w"],model,False,np.random.default_rng(8171)))

    def act(self,env,active):
        bucket=buckets(env.glob_i[:,0],np.rint(env.glob_f[:,0]*8))
        group=self.design[0,bucket] if self.assignment is None else self.design[self.assignment,bucket]
        op,cm,ds,_=self.actors[0].act(env,active & (group==0))
        for j in range(1,len(self.actors)):
            selected=active & (group==j)
            if selected.any():
                o,c,d,_=self.actors[j].act(env,selected)
                op[selected],cm[selected],ds[selected]=o[selected],c[selected],d[selected]
        return op,cm,ds,{}


def play(actor,p,ss,design,ids,full):
    actor.design=design
    rows=[]
    for off in range(0,len(ss),96):
        cohort=ss[off:off+96];n=len(cohort)
        actor.assignment=ids[off:off+96]
        env=make_env(actor.cfg,num_envs=n,seed=32984,backs=[p["back"]],stakes=[p["stake"]],endless=False,
                     max_ante=8,threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
        env.set_seeds(list(range(n)),cohort)
        active=np.ones(n,bool);out=[None]*n;tapes=[[] for _ in cohort]
        for _ in range(1400):
            if not active.any():break
            op,cm,ds,_=actor.act(env,active)
            picked=env.ops[np.arange(n),op]
            special={}
            for i in np.flatnonzero(active):
                if full or env.glob_f[i,0]==1. and env.glob_f[i,29] and picked[i,0]==6:
                    code=actioncode(picked[i],cm[i],ds[i])
                    if full:tapes[i].append(code)
                    if env.glob_f[i,0]==1. and env.glob_f[i,29] and picked[i,0]==6:
                        special[i]=(env.game(int(i)),code)
            _,done,tr=env.step(op,cm,ds);assert not np.any(tr&active)
            ends={r[0]:r for r in env.pop_episodes()};last=env.audit_last()
            for i in np.flatnonzero(active & done):
                pr=proof(last[i],special.get(i));w=verdict(pr);ep=ends[i]
                assert ep[1]==cohort[i] and ep[2:4]==(p["back"],p["stake"]) and ep[5]==bool(w) and not ep[9] and not ep[10]
                row=dict(seed=cohort[i],back=p["back"],stake=p["stake"],win=w,proof=pr,error=False,truncated=False,
                         option=int(actor.assignment[i]))
                if full:row["tape"]=tapes[i]
                out[i]=row;active[i]=False
        assert not active.any() and env.invalid_actions()==0
        rows.extend(out)
    return rows


def evaluate(p,ss):
    actor=RoutedActor(p)
    return play(actor,p,ss,np.array([p["phase_choices"]]),np.zeros(len(ss),int),True)


def main():
    q=argparse.ArgumentParser()
    q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args()
    from achievement_gate import certified
    if certified(a.back,a.stake)[0]>=24:return
    count,base=check_gate(a.back,a.stake)
    assert count<24 and not base.get("lowrank") and not base.get("budget")
    stage=stage_path(a.back,a.stake)
    folder=stage/"phase-1";folder.mkdir(exist_ok=True)
    common=ROOT/"runs/achievement-training/shared-first"
    donors=[base]+[read(common/f"candidate{t:02}.json") for t in (16,32)]
    experts=[]
    for d in donors:
        low=d.get("lowrank","")
        experts.append(dict(lowrank=low,weight_digest=sha(low.encode())))
    initial=sha(encode(base))
    p=dict(base,initial_attempt=initial,phase_source=sig(__file__),phase_experts=experts,phase_choices=[0]*6)
    plan=dict(source=p["phase_source"],parent=initial,expert_hashes=[ex["weight_digest"] for ex in experts],
              rounds=12,groups=30,variants=9,qualify="two positive matched development panels; then one frozen 40")
    if (folder/"plan.json").exists():assert plan==read(folder/"plan.json")
    else:write(folder/"plan.json",plan)
    actor=RoutedActor(p);probs=np.tile([.44,.30,.26],(6,1));elites={}
    for t in range(plan["rounds"]):
        state=folder/f"round{t+1:02}.json";fp=folder/f"games{t+1:02}.json"
        if state.exists():
            result=read(state);probs=np.array(result["next"]);elites.update({tuple(x["map"]):x["edge"] for x in result["top"]})
            continue
        rng=np.random.default_rng(51130+100*a.stake+t)
        maps=[(0,)*6]
        mode=tuple(map(int,probs.argmax(1)))
        if mode not in maps:maps.append(mode)
        if elites:
            old=max(elites,key=elites.get)
            if old not in maps:maps.append(old)
        while len(maps)<plan["variants"]:
            m=tuple(int(rng.choice(3,p=pr)) for pr in probs)
            if m not in maps:maps.append(m)
        ss=seeds(f"PHASE-FIT-{a.back}-{a.stake}",plan["groups"],plan["groups"]*t)
        starts=[];ids=[]
        for s in ss:
            for j in rng.permutation(len(maps)):starts.append(s);ids.append(j)
        rows=play(actor,p,starts,np.array(maps),np.array(ids),False);write(fp,rows)
        values=np.zeros((len(maps),len(ss)));lookup={s:j for j,s in enumerate(ss)}
        for row in rows:values[row["option"],lookup[row["seed"]]]=row["win"]+.026*min(8,row["proof"]["before_ante"])
        edge=(values-values[0]).mean(1);leaders=sorted(range(1,len(maps)),key=lambda j:-edge[j])[:3]
        counts=np.array([[.40 if k else .70 for k in range(3)] for _ in range(6)])
        for rank,j in enumerate(leaders):
            for b,k in enumerate(maps[j]):counts[b,k]+=3-rank
        probs=.48*probs+.52*counts/counts.sum(1,keepdims=True)
        top=[dict(map=list(maps[j]),edge=float(edge[j])) for j in leaders]
        for j in leaders:elites[maps[j]]=float(edge[j])
        write(state,dict(top=top,next=probs.tolist()))
        print("Phase fit",a.back,a.stake,t+1,top[0],flush=True)
    # Re-evaluate the eight best learned schedules on a new common training cohort.
    options=sorted(elites,key=lambda m:-elites[m])[:8]
    ss=seeds(f"PHASE-SELECT-{a.back}-{a.stake}",96);starts=[];ids=[]
    for s in ss:
        for j in range(len(options)):starts.append(s);ids.append(j)
    f=folder/"train-select.json"
    if not f.exists():write(f,play(actor,p,starts,np.array(options),np.array(ids),False))
    rows=read(f);totals=[sum(r["win"] for r in rows if r["option"]==j) for j in range(len(options))]
    selected=sorted(range(len(options)),key=lambda j:-totals[j])[:2]
    held={}
    for label,n in (("A",64),("B",80)):
        seeds_now=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-{label}",n)
        ref=stage/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
        if not ref.exists():
            ref=folder/f"baseline-{label}.json"
            if not ref.exists():
                m,c=deploy(base);write(ref,episodes(m,c,base,seeds_now)[0])
        baseline=read(ref);held[label]={}
        for j in (selected if label=="A" else [best]):
            policy=dict(p,phase_choices=list(options[j]))
            cp=folder/f"candidate{j+1:02}.json";write(cp,policy)
            fp=folder/f"held-{label}-{j+1}.json"
            if not fp.exists():write(fp,play(actor,policy,seeds_now,np.array([options[j]]),np.zeros(n,int),True))
            rr=read(fp);held[label][j+1]=paired(rr,baseline)
            write(folder/"development.json",held)
        if label=="A":
            best=max(selected,key=lambda j:held["A"][j+1]["wins"])
            if held["A"][best+1]["improved"]<=held["A"][best+1]["lost"]:break
    conf=held.get("B",{}).get(best+1);good=bool(conf and conf["improved"]>conf["lost"])
    write(folder/"decision.json",dict(first=held["A"],best=best+1,confirm=conf,qualified=good))
    if good and certified(a.back,a.stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(a.back,a.stake,folder="phase-1",alternative=evaluate)


if __name__=="__main__":main()
