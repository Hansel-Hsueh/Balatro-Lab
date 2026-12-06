"""One independent 128-game confirmation for an unexamined, newly trained recovery model."""
from pathlib import Path
import sys
from achievement_decks import inventory,stage_path
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import runner,behavior
from copy_blue_select import paired
from ladder_store import encode,sha


def prior(st,src):
    d=read(src/"decision.json");k=d.get("best");b=d.get("confirm")
    if not k or not b or (src/"protocol.json").exists():return None
    a=d.get("first",{}).get(str(k))
    if not a or min(a["n"],b["n"])<64:return None
    combined={key:a[key]+b[key] for key in ("n","wins","baseline","improved","lost")}
    if 5*combined["wins"]<3*combined["n"] or combined["improved"]<=combined["lost"]:return None
    source=src/f"candidate{k:02}.json";p=read(source)
    if not p.get("lowrank") or p["lowrank"]==read(src/"initial.json").get("lowrank"):return None
    return source,p,combined


def eligible(st):
    for src in sorted([*st.glob("blue-recovery-*"),*st.glob("purple-recovery-*")]):
        if not (src/"decision.json").exists():continue
        z=prior(st,src)
        if not z:continue
        _,p,_=z;h=behavior(p);d=st/("purple-confirm-"+h[:16])
        if (d/"decision.json").exists() and (not read(d/"decision.json")["qualified"] or (d/"summary.json").exists()):continue
        if any(behavior(read(q.parent/"candidate.json"))==h for q in st.rglob("protocol.json")
               if q.parent!=d and (q.parent/"candidate.json").exists()):continue
        return src
    return None


def verified(d):
    plan=read(d/"plan.json");f=ROOT/plan["source_model"];src=f.parent;st=d.parent
    assert sig(__file__)==plan["trainer"] and sig(f)==plan["sha"] and sig(src/"decision.json")==plan["source_decision"]
    cp,p,total=prior(st,src)
    assert cp==f and p==read(d/"candidate01.json") and d.name=="purple-confirm-"+behavior(p)[:16]
    old=read(src/"decision.json");k=old["best"]
    for label,record in (("A",old["first"][str(k)]),("B",old["confirm"])):
        assert paired(read(src/f"held-{label}-{k}.json"),read(src/f"baseline-{label}.json"))==record
    a=read(d/"decision.json");new=read(d/"held-C-1.json");ref=read(d/"baseline-C.json")
    assert len(new)==len(ref)==128 and {r["seed"] for r in new}==set(plan["seeds"])
    assert a["first"]["1"]==total and a["confirm"]==paired(new,ref)
    assert a["confirm"]["improved"]>a["confirm"]["lost"] and 5*(total["wins"]+a["confirm"]["wins"])>=3*(total["n"]+128)
    return True


def train(back,stake,folder):
    from achievement_gate import certified
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);src=st/folder;f,p,tot=prior(st,src);h=behavior(p)
    d=st/("purple-confirm-"+h[:16]);d.mkdir(exist_ok=True)
    orig=read(src/"plan.json");ref=ROOT/orig["reference"];assert sig(ref)==orig["reference_hash"]
    ss=seeds(f"PURPLE-RECOVERY-CONFIRM-{back}-{stake}-{h}",128)
    plan=dict(trainer=sig(__file__),source_model=f.relative_to(ROOT).as_posix(),sha=sig(f),source_decision=sig(src/"decision.json"),
              reference=orig["reference"],reference_hash=sig(ref),seeds=ss,prior=tot,
              rule="pooled A+B >=60% with net gains, new 128 must show paired gain and all three pooled >=60%")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:
        used=set(read(src/"positions.json")["training_seeds"])
        if (src/"prior-seeds.json").exists():used.update(read(src/"prior-seeds.json"))
        for pattern in ("games[0-9]*.json","held-*.json","baseline-*.json"):
            for q in src.glob(pattern):used.update(r["seed"] for r in read(q))
        assert not used&set(ss)
        write(d/"plan.json",plan);write(d/"prior-seeds.json",sorted(used|set(ss)));write(d/"candidate01.json",p)
    for label,model,target in (("ref",read(ref),"baseline-C.json"),("new",p,"held-C-1.json")):
        f=d/target
        if f.exists():continue
        results=[]
        for k in range(4):
            part=d/f"chunk-{label}-{k}.json"
            if not part.exists():write(part,runner(model,ss[k*32:(k+1)*32]))
            results+=read(part)
        write(f,results)
    result=paired(read(d/"held-C-1.json"),read(d/"baseline-C.json"))
    good=result["improved"]>result["lost"] and 5*(tot["wins"]+result["wins"])>=3*(tot["n"]+128)
    write(d/"decision.json",dict(best=1,first={"1":tot},confirm=result,qualified=good))
    print("Independent confirmation",back,stake,tot,result,good,flush=True)
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d);qualify(back,stake,d.name,runner)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]),sys.argv[3])
