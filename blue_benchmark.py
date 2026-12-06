"""One frozen cross-family selection among materially different, previously unexamined trained policies."""
from pathlib import Path
import sys
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_recovery import reference,evaluate as recovery_eval
from copy_blue_select import paired
from ladder_store import encode,sha


def runner(p,ss):
    if "blue_trade" in p:
        from blue_lineup_trade import evaluate
        return evaluate(p,ss)
    if p.get("round_policy"):
        from achievement_tactics import evaluate
        return evaluate(p,ss)
    return recovery_eval(p,ss)


def behavior(p):
    keys=("w","lowrank","budget","guard","tag_weights","vote_rules","phase_choices","phase_experts","round_policy",
          "market_student","public_guard","blue_value","blue_hand_order","blue_relay","blue_opening","blue_draw","blue_trade")
    return sha(encode({k:p[k] for k in keys if k in p}))


def evidence(folder):
    d=read(folder/"decision.json");k=d.get("best")
    if not k:return None
    a=d.get("first",{}).get(str(k));b=d.get("confirm")
    if not a or not set(("wins","n","baseline","improved","lost"))<=set(a):return None
    if not b and (folder/"development.json").exists():
        o=read(folder/"development.json").get("B",{})
        b=o if "wins" in o else o.get(str(k))
    return k,a,b


def choices(st):
    _,base=check_gate(st.parent.name,int(st.name[6:]))
    issued=set()
    for f in st.rglob("protocol.json"):
        cp=f.parent/"candidate.json"
        if cp.exists():issued.add(behavior(read(cp)))
    pool=[]
    for d in sorted(st.iterdir()):
        if not d.is_dir() or d.name.startswith("blue-benchmark") or not (d/"decision.json").exists():continue
        old=evidence(d)
        if not old:continue
        k,a,b=old;fp=d/f"candidate{k:02}.json"
        if not fp.exists() or not any(d.glob("train-*.json")) and not any(d.glob("games*.json")):continue
        p=read(fp)
        if "specialist_source" in p or "adaptive_market" in p or p.get("initial_attempt")!=sha(encode(base)) or behavior(p) in issued:continue
        win=a["wins"]+(b["wins"] if b else 0);n=a["n"]+(b["n"] if b else 0)
        if n<48 or win/n<.47:continue
        families=[key for key in ("blue_trade","blue_relay","blue_opening","blue_hand_order","blue_draw","blue_value","recovery_source",
                          "tag_weights","market_student","public_guard","vote_rules","phase_choices","budget","joint_source") if key in p]
        family=families[0] if families else "backbone";score=(win+24)/(n+48)
        pool.append((score,n,fp,behavior(p),family))
    selected=[];families=set()
    for score,n,f,h,family in sorted(pool,key=lambda x:(-x[0],-x[1],str(x[2]))):
        if family in families or h in issued:continue
        families.add(family);issued.add(h);selected.append(dict(file=f.relative_to(ROOT).as_posix(),sha=sig(f),behavior=h))
        if len(selected)==4:break
    return selected


def verified(d):
    plan=read(d/"plan.json");decision=read(d/"decision.json")
    if not decision["qualified"]:return False
    assert plan["implementation"]==sig(__file__)
    cp=read(d/"candidate01.json");target=read(d/"selection.json")["index"];src=plan["candidates"][target]
    assert sig(ROOT/src["file"])==src["sha"] and read(ROOT/src["file"])==cp and behavior(cp)==src["behavior"]
    assert all(r.get("sha256")!=sha(encode(cp)) for f in d.parent.rglob("protocol.json") if f.parent!=d for r in [read(f)])
    before=set();results={}
    for label,n in (("A",64),("B",80)):
        new=read(d/f"held-{label}-1.json");ref=read(d/f"baseline-{label}.json");ss={r["seed"] for r in new}
        assert len(ss)==n and not ss&before;before.update(ss)
        assert ss==set(seeds(f"BLUE-BENCH-HELD-{plan['back']}-{plan['stake']}-{label}",n))
        results[label]=paired(new,ref)
    a,b=results["A"],results["B"]
    assert a==decision["first"]["1"] and b==decision["confirm"]
    positive=a["improved"]>a["lost"] and b["improved"]>b["lost"]
    absolute=5*a["wins"]>=3*a["n"] and 5*b["wins"]>=3*b["n"]
    return positive or absolute


def train(back,stake):
    if stake>5 or max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-benchmark-1";d.mkdir(exist_ok=True);pf=d/"plan.json"
    if not pf.exists():
        candidates=choices(st);ref=reference(st)
        plan=dict(back=back,stake=stake,implementation=sig(__file__),candidates=candidates,reference=ref.relative_to(ROOT).as_posix(),
                  reference_hash=sig(ref),selection=48,validations=[64,80],limit=4,
                  rule="one unexamined selected policy; fresh A and B must each exceed the reference or each achieve 60%")
        write(pf,plan)
    plan=read(pf);assert plan["implementation"]==sig(__file__);candidates=plan["candidates"]
    if not candidates:
        write(d/"decision.json",dict(best=0,first={},confirm=None,qualified=False,reason="no eligible distinct candidate"));return
    scores=[];panel=seeds(f"BLUE-BENCH-SELECT-{back}-{stake}",48)
    for j,entry in enumerate(candidates):
        assert sig(ROOT/entry["file"])==entry["sha"];p=read(ROOT/entry["file"])
        fp=d/f"train-{j}.json"
        if not fp.exists():write(fp,runner(p,panel))
        rows=read(fp);scores.append(sum(r["win"]+.005*min(8,r["proof"]["before_ante"]) for r in rows))
    j=max(range(len(scores)),key=lambda k:scores[k]);p=read(ROOT/candidates[j]["file"])
    choice=dict(index=j,scores=scores,hash=sha(encode(p)))
    if (d/"selection.json").exists():assert read(d/"selection.json")==choice
    else:write(d/"selection.json",choice)
    f=d/"candidate01.json"
    if f.exists():assert read(f)==p
    else:write(f,p)
    print("Frozen benchmark finalist",back,stake,candidates[j]["file"],flush=True)
    ref=ROOT/plan["reference"];assert sig(ref)==plan["reference_hash"];result={}
    exclude=set(panel)
    for entry in candidates:
        folder=(ROOT/entry["file"]).parent
        for pattern in ("games[0-9]*.json","train-*.json","held-*.json","baseline-*.json","prior-seeds.json","positions.json"):
            for item in folder.glob(pattern):
                rows=read(item)
                if isinstance(rows,list):
                    exclude.update(r["seed"] if isinstance(r,dict) else r for r in rows if isinstance(r,str) or isinstance(r,dict) and "seed" in r)
                elif isinstance(rows,dict):exclude.update(rows.get("training_seeds",[]))
    for label,n in zip(("A","B"),plan["validations"]):
        ss=seeds(f"BLUE-BENCH-HELD-{back}-{stake}-{label}",n);assert not set(ss)&exclude;exclude.update(ss)
        baseline=d/f"baseline-{label}.json";f=d/f"held-{label}-1.json"
        if not baseline.exists():write(baseline,runner(read(ref),ss))
        if not f.exists():write(f,runner(p,ss))
        result[label]=paired(read(f),read(baseline));write(d/"development.json",result)
        print("Frozen benchmark",back,stake,label,result[label],flush=True)
        if label=="A" and result[label]["wins"]*5<3*n and result[label]["improved"]<=result[label]["lost"]:break
    write(d/"prior-seeds.json",sorted(exclude));a=result["A"];b=result.get("B")
    relative=b and a["improved"]>a["lost"] and b["improved"]>b["lost"]
    absolute=b and 5*a["wins"]>=3*a["n"] and 5*b["wins"]>=3*b["n"]
    good=bool(relative or absolute);write(d/"decision.json",dict(best=1,first={"1":a},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d);qualify(back,stake,folder=d.name,alternative=runner)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
