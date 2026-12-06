"""Transfer successful shop policies to the next uncleared stake and refit them on fresh games."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_budget import D,match
from achievement_decks import check_gate,episodes,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode,sha


def evaluate(p,ss):
    m,c=deploy(p)
    return match(m,c,p,ss,[p["budget"]],np.zeros(len(ss),int),False)


def validate(p):
    assert p["economic_transfer"]==sig(__file__)
    assert p["budget_source"]==sig(ROOT/"achievement_budget.py")


def reference(st,base):
    choices=[]
    for sub in ("shared-1","budget-1","focused-1","phase-1"):
        d=st/sub
        if not (d/"gate.json").exists():continue
        v=read(d/"decision.json");j=v["best"]
        a,b=v["first"][str(j)],v["confirm"]
        choices.append((a["wins"]+b["wins"],sub,j))
    if not choices:return None,None
    _,sub,j=max(choices);return sub,j


def main():
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int);a=q.parse_args()
    if certified(a.back,a.stake)[0]>=24:return
    st=stage_path(a.back,a.stake);count,base=check_gate(a.back,a.stake)
    assert count<24 and not any(k in base for k in ("phase_choices","budget","round_policy","market_student"))
    d=st/"econ-transfer-1";d.mkdir(exist_ok=True)
    sources=[stage_path(b,s)/"budget-1/candidate.json" for b,s in (("b_painted",3),("b_zodiac",6),("b_red",6))]
    sources=[f for f in sources if f.exists()]
    assert len(sources)>=2
    shared=ROOT/"runs/achievement-training/shared-first"
    options=[np.array(read(f)["budget"]) for f in sources]
    brains=[base]+[read(shared/f"candidate{t:02}.json") for t in (16,32)]
    plan_file=d/"plan.json"
    if plan_file.exists():ref_name,ref_round=read(plan_file)["reference"]
    else:ref_name,ref_round=reference(st,base)
    plan=dict(source=sig(__file__),parent=sha(encode(base)),donors=[sig(f) for f in sources],
              brains=[sha(p.get("lowrank","").encode()) for p in brains],reference=[ref_name,ref_round],
              fit_rounds=16,openings_per_round=32,candidates_per_round=9,checkpoints=[8,16])
    if plan_file.exists():assert read(plan_file)==plan
    else:write(plan_file,plan)
    p0=dict(base,initial_attempt=plan["parent"],budget_source=sig(ROOT/"achievement_budget.py"),
            economic_transfer=sig(__file__),guard=20)
    common=seeds(f"ECON-TRANSFER-START-{a.back}-{a.stake}",64)
    records=[]
    for ix,brain in enumerate(brains):
        p=dict(p0,lowrank=brain.get("lowrank",""))
        f=d/f"train-start-{ix}.json"
        if not f.exists():
            m,c=deploy(p);ss=[s for s in common for _ in options];which=np.tile(np.arange(len(options)),len(common))
            write(f,match(m,c,p,ss,options,which,True))
        rows=read(f)
        for j in range(len(options)):
            r=[x for x in rows if x["option"]==j]
            records.append((sum(x["win"] for x in r),sum(min(8,x["proof"]["before_ante"]) for x in r),-ix,-j))
    _,_,neg_i,neg_j=max(records);i,j=-neg_i,-neg_j
    anchor=options[j];m0=dict(p0,lowrank=brains[i].get("lowrank",""),economic_seed=sig(sources[j]),
                              economic_brain=plan["brains"][i]);m,c=deploy(m0)
    mu=anchor.copy();mom=np.zeros(D);var=np.zeros(D)
    for t in range(1,plan["fit_rounds"]+1):
        cp=d/f"candidate{t:02}.json";state=d/f"fit{t:02}.json"
        if cp.exists():
            mu=np.array(read(cp)["budget"]);stt=read(state);mom=np.array(stt["mom"]);var=np.array(stt["var"]);continue
        rng=np.random.default_rng(94093+100*a.stake+t)
        dirs=np.linalg.qr(rng.normal(size=(D,4)))[0].T*D**.5
        sd=.39/(1+.025*t);pop=np.vstack([mu+sd*dirs,mu-sd*dirs,[mu]]).clip(-3.7,3.7)
        ss=seeds(f"ECON-TRANSFER-FIT-{a.back}-{a.stake}",32,32*(t-1));starts=[];ix=[]
        for s in ss:
            for k in rng.permutation(len(pop)):starts.append(s);ix.append(k)
        rr=match(m,c,m0,starts,pop,np.array(ix),True);vals={k:{} for k in range(len(pop))}
        for row in rr:vals[row["option"]][row["seed"]]=row["win"]+.025*min(8,row["proof"]["before_ante"])
        mat=np.array([[vv[s] for s in ss] for vv in vals.values()])
        gradient=(mat[:4]-mat[4:8]).mean(1)@dirs/(4*sd)
        mom=.64*mom+.36*gradient;var=.88*var+.12*gradient**2
        mu=(mu+.15*(mom/(1-.64**t))/(np.sqrt(var/(1-.88**t))+.035)-.018*(mu-anchor)).clip(-3.4,3.4)
        write(d/f"games{t:02}.json",rr);write(state,dict(mom=mom.tolist(),var=var.tolist()))
        write(cp,dict(m0,budget=mu.tolist(),economic_fit=t))
        print("Transferred shop training",a.back,a.stake,t,flush=True)
    held={}
    for label,n in (("A",64),("B",80)):
        ss=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-{label}",n)
        if ref_name=="budget-1":ref=st/ref_name/(f"dev-{ref_round}.json" if label=="A" else "confirm.json")
        elif ref_name=="phase-1":ref=st/ref_name/f"held-{label}-{ref_round}.json"
        elif ref_name:ref=st/ref_name/f"held-{label}-{ref_round}.json"
        else:
            ref=st/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
            if not ref.exists():
                ref=d/f"baseline-{label}.json"
                if not ref.exists():
                    bm,bc=deploy(base);write(ref,episodes(bm,bc,base,ss)[0])
        baseline=read(ref);assert set(ss)=={r["seed"] for r in baseline};held[label]={}
        for k in (plan["checkpoints"] if label=="A" else [best]):
            p=read(d/f"candidate{k:02}.json");f=d/f"held-{label}-{k}.json"
            if not f.exists():write(f,match(m,c,p,ss,[p["budget"]],np.zeros(n,int),False))
            held[label][k]=paired(read(f),baseline)
            write(d/"development.json",held)
        if label=="A":
            best=max(held[label],key=lambda k:held[label][k]["wins"])
            if held["A"][best]["wins"]<=held["A"][best]["baseline"]:break
    confirmation=held.get("B",{}).get(best)
    positive=bool(confirmation and confirmation["improved"]>confirmation["lost"])
    aa=held["A"][best]
    absolute=bool(confirmation and aa["wins"]*5>=3*aa["n"] and confirmation["wins"]*5>=3*confirmation["n"]
                  and aa["wins"]+confirmation["wins"]>aa["baseline"]+confirmation["baseline"])
    write(d/"decision.json",dict(first=held["A"],best=best,confirm=confirmation,qualified=positive or absolute,
                                  absolute_target=absolute,selection_plan=sig(plan_file)))
    print("Transferred shop validation",a.back,a.stake,held,flush=True)
    if (positive or absolute) and certified(a.back,a.stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(a.back,a.stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":main()
