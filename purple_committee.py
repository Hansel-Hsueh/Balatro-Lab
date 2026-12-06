"""Choose a target-specific voting team from policy heads trained on recent high-stake games."""
from pathlib import Path
import sys
import numpy as np
from achievement_decks import LAB,check_gate,inventory,stage_path
from achievement_gate import certified
from achievement_phase_policy import play
from achievement_shared import ordinary
from achievement_vote import VoteActor,evaluate,validate
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import behavior
from blue_recovery import reference
from copy_blue_select import paired
from ladder_store import encode,sha


def head(p):
    if p.get("phase_experts"):return p["phase_experts"][0]["lowrank"]
    return p.get("lowrank","")


def sources(target):
    ref=reference(target);base=read(ref)
    candidates=[];seen={sha(head(base).encode())}
    for f in LAB.glob("b_*/stake-*/**/decision.json"):
        src=f.parent;stage=src.parent
        if not stage.name.startswith("stake-") or not src.name.startswith(("purple-recovery-","blue-recovery-","purple-voter-")):continue
        choice=read(f);k=choice.get("best");a=choice.get("first",{}).get(str(k));b=choice.get("confirm")
        if not a or not b or not (src/"plan.json").exists():continue
        cp=src/f"candidate{int(k):02}.json"
        if not cp.exists():continue
        p=read(cp);adapter=head(p)
        if not adapter:continue
        plan=read(src/"plan.json");n=a["n"]+b["n"]
        gain=(a["wins"]+b["wins"]-a["baseline"]-b["baseline"])/n
        rate=(a["wins"]+b["wins"])/n
        # Rank Purple experience first, then recent performance from another naturally unlocked stage.
        rank=(int(stage.name=="stake-6"),gain+.18*rate,int(plan.get("rounds",0)),str(cp))
        candidates.append((rank,cp,sha(adapter.encode()),stage.parent.name))
    ranked=[];backs=set()
    for _,cp,key,back in sorted(candidates,reverse=True):
        if key in seen or back in backs:continue
        backs.add(back);seen.add(key);ranked.append(cp)
        if len(ranked)==6:break
    return [ref,*ranked]


def make_model(base,ref,weights,rule):
    q={k:base[k] for k in ("back","stake","source","engine","parent","backbone")}
    q.update(w=ref["w"],initial_attempt=sha(encode(base)),phase_choices=[0]*6,phase_source=sig(ROOT/"achievement_phase_policy.py"),
             vote_source=sig(ROOT/"achievement_vote.py"),vote_rules=list(rule),
             phase_experts=[dict(lowrank=w,weight_digest=sha(w.encode())) for w in weights])
    return q


def evaluate_parent(p,ss):
    from purple_league import actual
    return actual(p,ss)


def verified(d):
    plan=read(d/"plan.json");z=read(d/"selection.json");p=read(d/"candidate01.json");a=read(d/"decision.json")
    assert plan["source"]==sig(__file__) and len(z["team"])==3
    validate(p)
    for i,spec in enumerate(p["phase_experts"]):
        donor=plan["sources"][z["team"][i]];f=ROOT/donor["path"];assert sig(f)==donor["hash"] and head(read(f))==spec["lowrank"]
    assert p["vote_rules"]==plan["rules"][z["rule"]] and all(behavior(read(q.parent/"candidate.json"))!=behavior(p) for q in d.parent.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").exists())
    change=0
    for label,n,record in (("A",64,a["first"]["1"]),("B",80,a["confirm"])):
        rows,baseline=read(d/f"held-{label}-1.json"),read(d/f"baseline-{label}.json")
        assert {r["seed"] for r in rows}==set(seeds(plan["tag"]+"-HELD-"+label,n)) and paired(rows,baseline)==record
        tapes={r["seed"]:r["tape"] for r in baseline};change+=sum(r["tape"]!=tapes[r["seed"]] for r in rows)
    return change>=8 and (all(r["improved"]>r["lost"] for r in (a["first"]["1"],a["confirm"])) or all(5*r["wins"]>=3*r["n"] for r in (a["first"]["1"],a["confirm"])))


def train(back,stake,g):
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);_,base=check_gate(back,stake);d=st/f"purple-committee-{g:03}";d.mkdir(exist_ok=True)
    pf=d/"plan.json"
    if not pf.exists():
        pool=sources(st);assert len(pool)>=4
        ref=read(pool[0]);rules=[ref.get("vote_rules",[1,1,0,0,0,0]),[1,1,1,1,1,1],[1,1,1,0,0,0],
             [0,1,0,1,0,1],[0,0,1,1,1,1],[1,0,1,0,1,0]]
        rules=[list(r) for r in dict.fromkeys(tuple(x) for x in rules)]
        write(pf,dict(source=sig(__file__),sources=[dict(path=f.relative_to(ROOT).as_posix(),hash=sig(f)) for f in pool],
            tag=f"PURPLE-COMMITTEE-{back}-{stake}-{g}",rules=rules,panels=[32,40,64,80],
            rule="two paired gains or 60% on both held panels, at least eight different trajectories, one formal sheet per behavior"))
    plan=read(pf);assert sig(__file__)==plan["source"];tag=plan["tag"]
    configs=[]
    for s in plan["sources"]:
        f=ROOT/s["path"];assert sig(f)==s["hash"];configs.append(read(f))
    exclusion=d/"prior-seeds.json"
    if not exclusion.exists():
        used=set()
        for item in plan["sources"]:
            folder=(ROOT/item["path"]).parent
            for pattern in ("games[0-9]*.json","train-*.json","prior-seeds.json","positions.json","held-*.json","baseline-*.json"):
                for f in folder.glob(pattern):
                    rec=read(f)
                    if isinstance(rec,dict):used.update(rec.get("training_seeds",[]))
                    elif isinstance(rec,list):used.update(v if isinstance(v,str) else v["seed"] for v in rec if isinstance(v,str) or isinstance(v,dict) and "seed" in v)
        for suffix,n in zip(("-HEADS","-RULES","-HELD-A","-HELD-B"),plan["panels"]):
            ids=set(seeds(tag+suffix,n));assert not ids&used;used.update(ids)
        write(exclusion,sorted(used))
    ss=seeds(tag+"-HEADS",32);scouts=[]
    for j,p in enumerate(configs):
        f=d/f"train-head-{j}.json"
        if not f.exists():
            solo={k:base[k] for k in ("back","stake","source","engine","parent","backbone")}
            solo.update(w=configs[0]["w"],lowrank=head(p))
            write(f,ordinary(solo,ss))
        scouts.append({r["seed"]:int(r["win"]) for r in read(f)})
    first=max(range(1,len(scouts)),key=lambda j:sum(scouts[j][s]*(1.6-.6*scouts[0][s]) for s in ss))
    rest=[j for j in range(1,len(scouts)) if j!=first]
    second=max(rest,key=lambda j:sum(scouts[j][s]*(1+.45*(not scouts[0][s])+.35*(not scouts[first][s])) for s in ss))
    team=[0,first,second];p=make_model(base,configs[0],[head(configs[j]) for j in team],plan["rules"][0])
    routes=plan["rules"];selection=d/"train-rules.json"
    if not selection.exists():
        ss=seeds(tag+"-RULES",40);actor=VoteActor(p)
        write(selection,play(actor,p,[s for s in ss for _ in routes],np.array(routes),np.tile(np.arange(len(routes)),len(ss)),False))
    matches=read(selection)
    ranks=[sum(r["win"]+.006*r["proof"]["before_ante"] for r in matches if r["option"]==j) for j in range(len(routes))]
    k=int(np.argmax(ranks));p=dict(p,vote_rules=routes[k]);write(d/"candidate01.json",p);write(d/"selection.json",dict(team=team,rule=k,scores=ranks))
    if any(behavior(read(q.parent/"candidate.json"))==behavior(p) for q in st.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").exists()):
        write(d/"decision.json",dict(best=1,qualified=False,first={},confirm=None,reason="previously examined behavior"));return
    held={};different=0
    for label,n in zip(("A","B"),plan["panels"][2:]):
        ss=seeds(tag+"-HELD-"+label,n);f=d/f"held-{label}-1.json";b=d/f"baseline-{label}.json"
        if not b.exists():write(b,evaluate_parent(configs[0],ss))
        if not f.exists():write(f,evaluate(p,ss))
        rr=read(f);ref=read(b);r=paired(rr,ref);held[label]=r
        prior={x["seed"]:x["tape"] for x in ref};different+=sum(x["tape"]!=prior[x["seed"]] for x in rr)
        write(d/"development.json",held)
        if r["improved"]<=r["lost"] and 5*r["wins"]<3*n:break
    good=len(held)==2 and different>=8 and (all(r["improved"]>r["lost"] for r in held.values()) or all(5*r["wins"]>=3*r["n"] for r in held.values()))
    write(d/"decision.json",dict(best=1,qualified=good,first={"1":held["A"]},confirm=held.get("B"),changed=different))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        assert verified(d);qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
