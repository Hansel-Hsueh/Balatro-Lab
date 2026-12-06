"""Select a new team from verified native winners and learn when to use each on an unfinished stake."""
from pathlib import Path
import sys
from achievement_decks import LAB,check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import behavior,runner
from blue_recovery import reference
from blue_relay import evaluate,files,fit_options,prototype,variant
from copy_blue_select import paired
from ladder_store import encode,sha

EXTERNAL=("blue_relay","round_policy","tag_weights","public_guard","market_student","adaptive_market","specialist_source",
          "blue_hand_order","blue_opening","blue_draw","blue_trade","purple_planets","purple_first_tag","purple_farm","purple_search","purple_swap","purple_combine")


def donor_pool(back,stake):
    try:
        original=files(back,stake)
    except ValueError as exc:
        if str(exc)!=f"No supported reference for {back}/{stake}":raise
        # Some stages have only a shop teacher; its real outcome remains the development reference.
        original=[]
    selected=[];seen=set()
    if original and not any(read(original[0]).get(k) for k in EXTERNAL):
        selected.append(original[0]);seen.add(behavior(read(original[0])))
    receipts=sorted(LAB.glob("*/stake-*/native-win.json"),key=lambda f:f.stat().st_mtime,reverse=True)
    for receipt in receipts:
        r=read(receipt)
        if r["stake"]<4:continue
        paths=[receipt.parent/"candidate.json",*receipt.parent.glob("*/candidate.json")]
        for f in paths:
            if not f.is_file():continue
            p=read(f)
            if sha(encode(p))!=r["candidate_sha256"]:continue
            if any(p.get(k) for k in EXTERNAL):break
            h=behavior(p)
            if h not in seen:
                selected.append(f);seen.add(h)
            break
        if len(selected)>=7:break
    for f in original[1:]:
        h=behavior(read(f))
        if h not in seen:selected.append(f);seen.add(h)
    assert len(selected)>=4
    return selected[:8]


def route_key(p):
    if "blue_relay" not in p:return (behavior(p),)*8
    config=p["blue_relay"]
    experts=[behavior(read(ROOT/e["file"])) for e in config["experts"]]
    return tuple(experts[j] for j in config["route"])


def actual(p,ss):
    if "purple_combine" in p:
        from purple_combine import evaluate as custom
    elif "purple_swap" in p:
        from purple_swap_policy import evaluate as custom
    elif "purple_search" in p:
        from purple_public_policy import evaluate as custom
    elif "purple_planets" in p:
        from purple_planets import evaluate as custom
    elif "purple_farm" in p:
        from purple_farm import evaluate as custom
    elif "purple_first_tag" in p:
        from purple_first_tag import games as custom
    else:custom=runner
    return custom(p,ss)


def train(back,stake,g):
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);_,base=check_gate(back,stake);d=st/f"purple-relay-{g:03}";d.mkdir(exist_ok=True)
    pf=d/"plan.json"
    if not pf.exists():
        options=donor_pool(back,stake);ref=reference(st)
        write(pf,dict(league=True,trainer=sig(__file__),back=back,stake=stake,generation=g,
                      options=[{"file":f.relative_to(ROOT).as_posix(),"sha":sig(f)} for f in options],
                      reference=ref.relative_to(ROOT).as_posix(),ref_hash=sig(ref),panels=[32,48,64,80]))
    plan=read(pf);assert plan["league"] and sig(__file__)==plan["trainer"]
    seed_tag=f"PURPLE-NATIVE-TEAM-{back}-{stake}-{g}";results=[];fileset=[]
    for j,z in enumerate(plan["options"]):
        f=ROOT/z["file"];assert sig(f)==z["sha"];fileset.append(f)
        p=dict(read(f),back=back,stake=stake)
        evidence=d/f"train-donor-{j}.json"
        if not evidence.exists():write(evidence,actual(p,seeds(seed_tag+"-SCOUT",32)))
        rows=read(evidence);w=sum(r["win"] for r in rows)
        middle=sum(r["proof"]["before_ante"]>=4 for r in rows)
        late=sum(r["proof"]["before_ante"]>=6 for r in rows)
        results.append((w+.012*sum(r["proof"]["before_ante"] for r in rows),middle+w*.18,(w+2.)/(late+5.)))
    others=list(range(1,len(results)))
    overall=max(others,key=lambda j:results[j][0]);others.remove(overall)
    early=max(others,key=lambda j:results[j][1]);others.remove(early)
    late=max(others,key=lambda j:results[j][2])
    team=[fileset[j] for j in (0,early,late,overall)]
    model=prototype(base,team)
    routes=[[0]*8,[3]*8,[1,1,3,3,1,1,2,2],[0,1,3,3,0,1,0,2],[0,0,3,3,0,0,2,2],
            [1,1,0,3,1,1,0,2],[0,3,3,3,3,0,2,2],[3,3,3,3,3,1,2,3]]
    if g>2:
        import numpy as np
        rng=np.random.default_rng(283015+g)
        for base_route in routes[2:5]:
            new=base_route.copy();i=int(rng.integers(0,8));new[i]=(new[i]+int(rng.integers(1,4)))%4
            if new not in routes:routes.append(new)
    ranks=fit_options(model,seeds(seed_tag+"-ROUTES",48),routes,d/"train-routes.json")
    best=max(range(len(ranks)),key=ranks.__getitem__);winner=variant(model,routes[best])
    write(d/"candidate01.json",winner);write(d/"team.json",dict(results=results,chosen=[0,early,late,overall],scores=ranks))
    key=route_key(winner)
    if any(route_key(read(q.parent/"candidate.json"))==key for q in st.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").is_file()):
        write(d/"decision.json",dict(best=1,first={},confirm=None,qualified=False,reason="same deployed behavior already examined"))
        return
    held={};ref=ROOT/plan["reference"];assert sig(ref)==plan["ref_hash"]
    for label,n in zip(("A","B"),plan["panels"][2:]):
        panel=seeds(seed_tag+"-HELD-"+label,n);b=d/f"baseline-{label}.json";f=d/f"held-{label}-1.json"
        if not b.exists():write(b,actual(read(ref),panel))
        if not f.exists():write(f,evaluate(winner,panel))
        held[label]=paired(read(f),read(b));write(d/"development.json",held)
        if held[label]["improved"]<=held[label]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=1,first={"1":held["A"]},confirm=held.get("B"),qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":
    back,stake,g=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    pf=stage_path(back,stake)/f"purple-relay-{g:03}"/"plan.json"
    digest=read(pf)["trainer"] if pf.is_file() else sig(__file__)
    if digest==sig(__file__):
        train(back,stake,g)
    else:
        import runpy
        assert len(digest)==64 and all(c in "0123456789abcdef" for c in digest)
        archived=ROOT/".runtime/copy60/trainer-code"/digest/"purple_league.py"
        assert sig(archived)==digest
        runpy.run_path(str(archived),run_name="__main__")
