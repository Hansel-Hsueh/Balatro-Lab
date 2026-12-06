"""Issue one fixed sheet for a changed, independently confirmed Gold or Plasma policy."""
import secrets
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
if sys.argv[1:2]==["run-purple"]:sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
from az_campaign import az,read,sig,write
from copy_session import OUT,R,target
from ladder_store import _table,encode,put,sha,read as file_bytes,verdict

GOLD=ROOT/"runs/gold-collection"
ACCEPT=GOLD/"original-checkered-qualified.json"


def original_wins():
    return _table(file_bytes(R/"exports/black-cleared/1/profile.jkr"))["deck_usage"]["b_checkered"]["wins"][8]


def verify_sheet(p,rows,seeds):
    assert sig(az.__file__)==p["engine"]
    assert len(rows)==len(set(seeds))==len(seeds)==40 and set(seeds)=={r["seed"] for r in rows}
    for r in rows:
        g=az.Game(r["seed"],p.get("back","b_plasma"),p["stake"],False)
        for move in r["tape"]:g.step(move)
        assert g.is_terminal() and g.run_won==bool(verdict(r["proof"]))==bool(r["win"])
        assert g.chips==r["proof"]["score"] and g.ante==r["proof"]["after_ante"]


def gold_certificate():
    if not ACCEPT.is_file():return None
    pin=read(ACCEPT);d=ROOT/pin["qualification"];p=read(d/"candidate.json");q=read(d/"protocol.json")
    rows=read(d/"gate.json");summary=read(d/"summary.json")
    assert q["identity"]==target()[0]["identity"] and pin["original_gold_wins"]==original_wins()>0
    assert q["sha256"]==pin["candidate_sha256"]==summary["candidate_sha256"]==sha(encode(p))
    assert pin["gate_sha256"]==sig(d/"gate.json") and summary["replayed"]==40 and p["back"]=="b_checkered" and p["stake"]==8
    assert p["route_source"]==sig(ROOT/"gold_route.py")
    if "paired_spend" in p:
        from paired_shop_value import binding
        assert p["paired_spend"]["binding"]==binding("gold") and p["paired_spend"]["fit"]==sig(d.parent/"fit.json")
    if "shop_risk" in p:
        assert p["shop_risk"]["source"]==sig(ROOT/"shop_loss_risk.py") and p["shop_risk"]["fit"]==sig(d.parent/"risk-fit.json")
    if "gold_phases" in p:
        from gold_phase_route import donors
        donors(p)
    elif "market_student" in p:
        from market_assess import validate
        validate(p)
    elif "shop_pairs" in p:
        from gold_shop_pairs import TEACHER
        assert p["shop_pairs"]["source"]==sig(ROOT/"gold_shop_pairs.py") and p["shop_pairs"]["teacher"]==sig(TEACHER)
    assert q["minimum"]==24 and len(q["seeds"])==len(set(q["seeds"]))==len(rows)==40
    assert {r["seed"] for r in rows}==set(q["seeds"]) and all(r["replayed"] and verdict(r["proof"])==r["win"] for r in rows)
    wins=sum(r["win"] for r in rows);assert wins==summary["wins"] and wins>=24
    return wins,p,d


def trial_ready(study):
    f=study/"decision.json"
    if not f.exists():return False
    choice=read(f)
    if not choice["qualified"]:return False
    if "results" in choice:a,b=[choice["results"][k] for k in ("A","B")]
    else:a=choice["first"][str(choice["best"])];b=choice["confirm"]
    assert all(x and x["improved"]>x["lost"] for x in (a,b))
    return True


def next_study(allow_gold=True):
    if allow_gold and not ACCEPT.is_file():
        for d in [GOLD/"checkered-shop-pairs",GOLD/"checkered-phase-policies",GOLD/"checkered-risk-shopping",GOLD/"checkered-matched-spend",*sorted(GOLD.glob("checkered-teacher-shop-*"))]:
            summary=d/"official/summary.json"
            if trial_ready(d) and (not summary.exists() or read(summary)["wins"]>=24):return "gold",d
    from copy_curriculum import registry
    st=registry()[0]
    if not (st.stage(6)/"gate-result.json").exists() or st.gate_count(6)<24:
        for d in [OUT/"stake-6-phase-routing",OUT/"stake-6-risk-shopping",OUT/"stake-6-matched-spend",*sorted(OUT.glob("stake-6-teacher-shop-*")),*sorted(OUT.glob("stake-6-purple-lineup-*")),*sorted(OUT.glob("stake-6-purple-growth-*")),*sorted(OUT.glob("stake-6-purple-triplet-*")),*sorted(OUT.glob("stake-6-purple-farm-*")),*sorted(OUT.glob("stake-6-purple-search-*")),*sorted(OUT.glob("stake-6-purple-swap-*"))]:
            if trial_ready(d) and not (d/"official/summary.json").exists():return "purple",d
    return None


def issue(domain,study):
    assert trial_ready(study)
    choice=read(study/"decision.json");p=read(study/f"candidate{int(choice['best']):02}.json");h=sha(encode(p))
    d=study/"official";d.mkdir(exist_ok=True)
    if (d/"candidate.json").exists():assert read(d/"candidate.json")==p
    else:write(d/"candidate.json",p)
    if domain=="purple":
        from copy_curriculum import registry,source_unchanged
        st=registry()[0];s=st.stage(6)
        assert source_unchanged() and p["parent_sha256"]==sig(st.stage(5)/"frozen/model")
        if (s/"protocol.json").exists() and read(s/"protocol.json")["candidate_sha256"]!=h:
            old=read(s/"protocol.json")["candidate_sha256"];assert st.gate_count(6,old)<24
            st.retire_failed(6,old)
        q=read(s/"protocol.json") if (s/"protocol.json").exists() else st.start(6,encode(p))
        assert q["candidate_sha256"]==h
    else:
        assert domain=="gold" and p["back"]=="b_checkered" and p["stake"]==8 and original_wins()>0
        if (d/"protocol.json").exists():q=read(d/"protocol.json")
        else:
            used=set()
            for path in (ROOT/"runs/achievement-decks",R/"ladder",ROOT/".runtime/ladder_private",GOLD):
                for f in path.rglob("protocol.json"):
                    other=read(f);assert other.get("sha256",other.get("candidate_sha256"))!=h
                    used.update(other.get("seeds",[]))
            ss=set()
            while len(ss)<40:
                v="".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
                if v not in used:ss.add(v)
            q=dict(back="b_checkered",stake=8,sha256=h,seeds=sorted(ss),minimum=24,identity=target()[0]["identity"])
        assert q["sha256"]==h
    ss=q["seeds"];training=set()
    for pat in ("held-*.json","train-*.json","wave*.json","parent-B.json","baseline-B.json"):
        for f in study.glob(pat):
            rr=read(f)
            if isinstance(rr,list):training.update(r["seed"] for r in rr if "seed" in r)
    if "shop_risk" in p:
        fit=study/"risk-fit.json"
        assert p["shop_risk"]["fit"]==sig(fit) and p["shop_risk"]["source"]==sig(ROOT/"shop_loss_risk.py")
        training.update(read(fit)["training_seeds"])
    if "paired_spend" in p:
        from paired_shop_value import binding,paths
        assert p["paired_spend"]["binding"]==binding(domain) and p["paired_spend"]["fit"]==sig(study/"fit.json")
        training.update(read(paths(domain)[1])["training_seeds"])
    if "blue_trade" in p:
        from blue_lineup_trade import FIT,validate
        validate(p)
        training.update(read(FIT/"values.json")["training_seeds"])
        assert read(study/"plan.json")["trainer"]==sig(ROOT/"purple_plasma.py")
    if "plasma_growth" in p:
        from plasma_growth import FIT,validate
        validate(p)
        training.update(read(FIT)["training_seeds"])
        assert read(study/"plan.json")["source"]==sig(ROOT/"plasma_growth_study.py")
    if "purple_swap" in p:
        from purple_swap_policy import validate
        from purple_branch_fit import OUT as swap_training
        validate(p)
        training.update(read(swap_training/"fit.json")["training_seeds"])
    if "purple_search" in p:
        from purple_public_policy import validate
        from purple_branch_fit import OUT as search_training
        validate(p)
        training.update(read(search_training/"fit.json")["training_seeds"])
    if "purple_farm" in p:
        from purple_farm import validate
        validate(p)
    if "plasma_triplet" in p:
        assert p["plasma_triplet"]["source"]==sig(ROOT/"plasma_triplet.py")
        training.update(read(study/"prior-seeds.json"))
    assert not training.intersection(ss)
    if (d/"protocol.json").exists():assert read(d/"protocol.json")==q
    else:write(d/"protocol.json",q)
    if not (d/"games.json").exists():
        subprocess.run([sys.executable,"-u",__file__,"run-"+domain,str(d)],check=True)
    rows=read(d/"games.json");verify_sheet(p,rows,ss)
    back="b_plasma" if domain=="purple" else "b_checkered"
    rows=[dict(r,back=back,stake=p["stake"],candidate_sha256=h,replayed=True,error=False,truncated=False) for r in rows]
    wins=sum(r["win"] for r in rows);write(d/"gate.json",rows)
    summary=dict(back=back,stake=p["stake"],n=40,wins=wins,minimum=24,replayed=40,candidate_sha256=h)
    if domain=="purple":
        rep=dict(stake=6,back=back,candidate_sha256=h,games=rows)
        if (s/"gate-result.json").exists():assert read(s/"gate-result.json")==rep
        else:put(s/"gate-result.json",encode(rep))
        assert st.gate_count(6,h)==wins
    elif wins>=24:
        write(d/"summary.json",summary)
        pin=dict(candidate_sha256=h,gate_sha256=sig(d/"gate.json"),original_gold_wins=original_wins(),
                 qualification=d.relative_to(ROOT).as_posix())
        if ACCEPT.exists():assert read(ACCEPT)==pin
        else:put(ACCEPT,encode(pin))
    write(d/"summary.json",summary)
    print("Specialist formal",back,p["stake"],wins,"/40",flush=True)


if __name__=="__main__":
    command=sys.argv[1];d=Path(sys.argv[2])
    if command in ("gold","purple"):issue(command,d)
    else:
        p=read(d/"candidate.json");ss=read(d/"protocol.json")["seeds"]
        if "purple_swap" in p and command=="run-purple":
            from purple_swap_policy import evaluate
            rows=evaluate(p,ss)
        elif "purple_search" in p and command=="run-purple":
            from purple_public_policy import evaluate
            rows=evaluate(p,ss)
        elif "purple_farm" in p and command=="run-purple":
            from purple_farm import evaluate
            rows=evaluate(p,ss)
        elif "plasma_triplet" in p and command=="run-purple":
            from plasma_triplet import evaluate
            rows=evaluate(p,ss)
        elif "plasma_growth" in p and command=="run-purple":
            from plasma_growth_study import evaluate
            rows,_=evaluate(p,ss)
        elif "blue_trade" in p and command=="run-purple":
            from purple_plasma import evaluate
            rows,_=evaluate(p,ss)
        elif "paired_spend" in p and command in ("run-gold","run-purple"):
            from paired_shop_value import evaluate
            rows,_=evaluate(p,ss)
        elif "shop_risk" in p and command in ("run-gold","run-purple"):
            from shop_loss_risk import evaluate
            rows,_=evaluate(p,ss)
        elif command=="run-purple":
            if "plasma_phases" in p:
                from plasma_phases import evaluate
                rows=evaluate(p,ss)
            else:
                from market_assess import plasma_games
                rows,_=plasma_games(p,ss)
        elif command=="run-gold":
            if "gold_phases" in p:
                from gold_phase_route import evaluate
                rows=evaluate(p,ss)
            elif "shop_pairs" in p:
                from gold_shop_pairs import evaluate
                rows,_=evaluate(p,ss)
            else:
                from market_assess import regular_games
                rows,_=regular_games(p,ss)
        else:raise ValueError(command)
        write(d/"games.json",rows)
