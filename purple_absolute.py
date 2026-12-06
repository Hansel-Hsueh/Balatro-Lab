"""Finish an absolute-strength assessment for a materially changed player that received only panel A."""
from functools import lru_cache
from pathlib import Path
import sys
from achievement_decks import inventory,stage_path
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import behavior
from blue_recovery import reference
from copy_blue_select import paired
from ladder_store import encode,sha


def identity(p):
    extra={k:p[k] for k in ("purple_search","purple_farm","purple_first_tag","purple_planets") if k in p}
    return sha(encode([behavior(p),extra]))


def evaluate(p,ss):
    if "purple_search" in p:
        from purple_public_policy import evaluate as study
    else:
        from purple_league import actual as study
    return study(p,ss)


def evidence(st):
    stamps=[f.stat().st_mtime_ns for pattern in ("*/held-A-*.json","*/held-B-*.json","**/protocol.json","purple-absolute-*/decision.json") for f in st.glob(pattern)]
    return scan(st,max(stamps,default=0))


@lru_cache(128)
def scan(st,stamp):
    first=[];panels={}
    for f in st.glob("*/held-*-*.json"):
        if f.parent.name.startswith("purple-absolute-"):continue
        parts=f.stem.split("-")
        if len(parts)!=3 or not parts[2].isdigit() or parts[1] not in ("A","B"):continue
        cp=f.parent/f"candidate{int(parts[2]):02}.json"
        if not cp.is_file():continue
        key=identity(read(cp));rows=read(f)
        if not isinstance(rows,list) or not rows or "win" not in rows[0]:continue
        n=len(rows);w=sum(r["win"] for r in rows);panels.setdefault(key,[]).append((parts[1],w,n))
        if parts[1]!="A" or n<64 or 5*w<3*n:continue
        ref=f.parent/"baseline-A.json"
        if not ref.is_file():continue
        base=read(ref)
        if {r["seed"] for r in base}!={r["seed"] for r in rows}:continue
        a=paired(rows,base);old={r["seed"]:r.get("tape") for r in base}
        changed=sum(bool(r.get("tape")) and r["tape"]!=old[r["seed"]] for r in rows)
        if changed>=8 and a["improved"]+a["lost"]>=2:first.append((w/n,changed,key,cp))
    if not first:return None
    issued={identity(read(q.parent/"candidate.json")) for q in st.rglob("protocol.json") if (q.parent/"candidate.json").exists()}
    for _,_,key,cp in sorted(first,key=lambda r:(-r[0],-r[1],str(r[3]))):
        d=st/("purple-absolute-"+key[:16])
        if (d/"decision.json").exists() and (not read(d/"decision.json")["qualified"] or (d/"summary.json").exists()):continue
        if key in issued and not (d/"protocol.json").exists():continue
        if all(label=="A" and 5*w>=3*n for label,w,n in panels[key]):return cp
    return None


def verified(d):
    plan=read(d/"plan.json");decision=read(d/"decision.json");src=ROOT/plan["model"];p=read(src)
    assert plan["source"]==sig(__file__) and sig(src)==plan["model_hash"] and p==read(d/"candidate01.json")
    assert identity(p)==plan["identity"] and all(identity(read(q.parent/"candidate.json"))!=identity(p)
        for q in d.parent.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").exists())
    orig=ROOT/plan["original_a"];assert sig(orig)==plan["original_hash"]
    arows=read(orig);base=read(orig.parent/"baseline-A.json");a=paired(arows,base)
    old={r["seed"]:r["tape"] for r in base}
    assert a["n"]>=64 and 5*a["wins"]>=3*a["n"] and a["improved"]+a["lost"]>=2
    assert sum(r["tape"]!=old[r["seed"]] for r in arows)>=8
    checked={r["seed"] for r in arows}
    for label,n,group in (("B",80,decision["first"]["1"]),("C",128,decision["confirm"])):
        rows=read(d/f"held-{label}-1.json");prior=read(d/f"baseline-{label}.json");ss={r["seed"] for r in rows}
        assert ss==set(seeds(plan["tag"]+"-"+label,n)) and not ss&checked and len(rows)==n;checked.update(ss)
        assert paired(rows,prior)==group and group["wins"]*5>=3*n
    return True


def train(back,stake,relative):
    from achievement_gate import certified
    st=stage_path(back,stake);src=(st/relative).resolve()
    assert src.is_relative_to(st) and src.name.startswith("candidate")
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    p=read(src);key=identity(p);d=st/("purple-absolute-"+key[:16]);d.mkdir(exist_ok=True);pf=d/"plan.json"
    if not pf.exists():
        assert evidence(st)==src
        k=int(src.stem[9:]);orig=src.parent/f"held-A-{k}.json";ref=reference(st)
        plan=dict(source=sig(__file__),model=src.relative_to(ROOT).as_posix(),model_hash=sig(src),identity=key,
                  original_a=orig.relative_to(ROOT).as_posix(),original_hash=sig(orig),reference=ref.relative_to(ROOT).as_posix(),
                  reference_hash=sig(ref),tag=f"PURPLE-ABSOLUTE-{back}-{stake}-{key}",panels=[80,128],
                  rule="A >=60% and materially different actions and outcomes, no previous B or formal sheet, B and C must each reach 60%")
        used=set()
        for pattern in ("train-*.json","games[0-9]*.json","held-*.json","baseline-*.json","prior-seeds.json","positions.json"):
            for f in src.parent.glob(pattern):
                rows=read(f)
                if isinstance(rows,dict):used.update(rows.get("training_seeds",[]))
                elif isinstance(rows,list):used.update(r if isinstance(r,str) else r["seed"] for r in rows if isinstance(r,str) or isinstance(r,dict) and "seed" in r)
        for label,n in zip(("B","C"),plan["panels"]):
            panel=set(seeds(plan["tag"]+"-"+label,n));assert not panel&used;used.update(panel)
        write(d/"prior-seeds.json",sorted(used));write(d/"candidate01.json",p);write(pf,plan)
    plan=read(pf);ref=ROOT/plan["reference"];assert sig(ref)==plan["reference_hash"] and sig(src)==plan["model_hash"] and sig(__file__)==plan["source"]
    results={}
    for label,n in zip(("B","C"),plan["panels"]):
        ss=seeds(plan["tag"]+"-"+label,n)
        for name,model in ((f"held-{label}-1",p),(f"baseline-{label}",read(ref))):
            f=d/(name+".json")
            if not f.exists():
                rows=[]
                for i in range(0,n,40):
                    part=d/f"chunk-{name}-{i}.json"
                    if not part.exists():write(part,evaluate(model,ss[i:i+40]))
                    rows+=read(part)
                write(f,rows)
        results[label]=paired(read(d/f"held-{label}-1.json"),read(d/f"baseline-{label}.json"))
        if 5*results[label]["wins"]<3*n:break
    good=len(results)==2 and all(5*r["wins"]>=3*r["n"] for r in results.values())
    write(d/"decision.json",dict(best=1,qualified=good,first={"1":results["B"]},confirm=results.get("C")))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d);qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]),sys.argv[3])
