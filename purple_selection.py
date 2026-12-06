"""One cross-family evaluation of a previously unexamined trained Purple policy per deck."""
from pathlib import Path
import sys
from achievement_decks import inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import behavior,choices,runner
from blue_recovery import reference
from copy_blue_select import paired
from ladder_store import encode,sha


def verified(d):
    plan=read(d/"plan.json")
    assert plan["implementation"]==sig(__file__)
    cp=read(d/"candidate01.json")
    pick=read(d/"selection.json")["index"]
    entry=plan["candidates"][pick]
    assert cp==read(ROOT/entry["file"]) and sig(ROOT/entry["file"])==entry["sha"]
    assert behavior(cp)==entry["behavior"]
    for prot in d.parent.rglob("protocol.json"):
        if prot.parent!=d and (prot.parent/"candidate.json").exists():
            assert behavior(read(prot.parent/"candidate.json"))!=behavior(cp)
    decision=read(d/"decision.json")
    for label,count,record in (("A",64,decision["first"]["1"]),("B",80,decision["confirm"])):
        new=read(d/f"held-{label}-1.json")
        old=read(d/f"baseline-{label}.json")
        assert len(new)==count and {v["seed"] for v in new}==set(seeds(plan["tag"]+"-"+label,count))
        assert record==paired(new,old) and record["improved"]>record["lost"]
    return True


def train(back):
    if max(inventory()[back],default=0)!=5 or certified(back,6)[0]>=24:
        return
    st=stage_path(back,6)
    d=st/"purple-selection-1"
    d.mkdir(exist_ok=True)
    if (d/"decision.json").exists():
        decision=read(d/"decision.json")
        if not decision["qualified"] or (d/"summary.json").exists():
            return
    pf=d/"plan.json"
    if not pf.exists():
        ref=reference(st)
        write(pf,dict(implementation=sig(__file__),candidates=choices(st),reference=ref.relative_to(ROOT).as_posix(),
                      reference_hash=sig(ref),tag="PURPLE-UNEXAMINED-"+back,panels=[48,64,80]))
    plan=read(pf)
    assert sig(__file__)==plan["implementation"]
    options=plan["candidates"]
    if not options:
        write(d/"decision.json",dict(best=0,first={},confirm=None,qualified=False,reason="no eligible new policy"))
        return
    scores=[]
    used=set()
    for j,entry in enumerate(options):
        source=ROOT/entry["file"]
        assert sig(source)==entry["sha"]
        for pattern in ("games[0-9]*.json","train-*.json","held-*.json","baseline-*.json","prior-seeds.json","positions.json"):
            for f in source.parent.glob(pattern):
                rows=read(f)
                if isinstance(rows,dict):
                    used.update(rows.get("training_seeds",[]))
                elif isinstance(rows,list):
                    used.update(r if isinstance(r,str) else r["seed"] for r in rows if isinstance(r,str) or isinstance(r,dict) and "seed" in r)
        ss=seeds(plan["tag"]+"-SELECT",48)
        f=d/f"train-{j}.json"
        if not f.exists():
            write(f,runner(read(source),ss))
        scores.append(sum(r["win"]+.005*min(8,r["proof"]["before_ante"]) for r in read(f)))
    assert not set(ss)&used
    used.update(ss)
    j=max(range(len(scores)),key=lambda z:scores[z])
    write(d/"selection.json",dict(index=j,scores=scores))
    winner=read(ROOT/options[j]["file"])
    write(d/"candidate01.json",winner)
    ref=ROOT/plan["reference"]
    assert sig(ref)==plan["reference_hash"]
    results={}
    for label,count in zip(("A","B"),plan["panels"][1:]):
        ss=seeds(plan["tag"]+"-"+label,count)
        assert not set(ss)&used
        used.update(ss)
        for f,p in ((d/f"held-{label}-1.json",winner),(d/f"baseline-{label}.json",read(ref))):
            if not f.exists():
                write(f,runner(p,ss))
        results[label]=paired(read(d/f"held-{label}-1.json"),read(d/f"baseline-{label}.json"))
        write(d/"development.json",results)
        print(back,label,results[label],flush=True)
        if results[label]["improved"]<=results[label]["lost"]:
            break
    write(d/"prior-seeds.json",sorted(used))
    good=len(results)==2 and all(r["improved"]>r["lost"] for r in results.values())
    write(d/"decision.json",dict(best=1,first={"1":results["A"]},confirm=results.get("B"),qualified=good))
    if good and certified(back,6)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d)
        qualify(back,6,d.name,runner)


if __name__=="__main__":
    train(sys.argv[1])
