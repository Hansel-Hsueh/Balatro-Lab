"""Apply the existing absolute readiness rule to a new policy with both complete paired studies."""
from functools import lru_cache
from pathlib import Path
import sys
from achievement_decks import BACKS,check_gate,inventory,stage_path
from achievement_ready import verified
from az_campaign import ROOT,read,sig,write
from blue_priority import permitted
from copy_blue_select import paired
from ladder_store import encode,sha
from purple_league import actual,route_key


def record(d):
    choice=read(d/"decision.json");k=choice.get("best")
    if not k or choice.get("qualified") or (d/"gate.json").exists():return None
    a=choice.get("first",{}).get(str(k));b=choice.get("confirm")
    if not a or not b or a.get("n")!=64 or b.get("n")!=80:return None
    if not (5*a["wins"]>=3*a["n"] and 5*b["wins"]>=3*b["n"] and a["improved"]>a["lost"] and
            a["improved"]+b["improved"]>a["lost"]+b["lost"]):return None
    f=d/f"candidate{int(k):02}.json"
    if not f.is_file():return None
    return k,f,a,b


def next_ready():
    profile=inventory()
    for back in BACKS:
        n=max(profile.get(back,{}),default=0)+1
        if n>6 or not permitted(profile,back,n):continue
        st=stage_path(back,n)
        for prefix in ("purple-relay-*","purple-recovery-*","blue-recovery-*","purple-combine-*","purple-swap-*","purple-search-*"):
            for d in sorted(st.glob(prefix)):
                if (d/"decision.json").exists() and record(d):
                    if not (d/"readiness-rejected.json").exists():return back,n,d.name
    return None


def examine(back,n,folder):
    from achievement_gate import certified
    from achievement_budget_gate import qualify
    st=stage_path(back,n);d=st/folder;item=record(d)
    if not item or max(inventory().get(back,{}),default=0)+1!=n or certified(back,n)[0]>=24:return
    k,f,a,b=item;p=read(f);h=sha(encode(p));assert p["initial_attempt"]==sha(encode(check_gate(back,n)[1]))
    tested=set();changed={};checks={}
    for label,wanted in (("A",a),("B",b)):
        fp=d/f"held-{label}-{k}.json";bp=d/f"baseline-{label}.json";new=read(fp);old=read(bp)
        assert paired(new,old)==wanted
        old_tapes={r["seed"]:r["tape"] for r in old};ids={r["seed"] for r in new}
        assert not ids&tested and ids==set(old_tapes);tested.update(ids)
        changed[label]=sum(r["tape"]!=old_tapes[r["seed"]] for r in new)
        checks[label]=dict(candidate=sig(fp),reference=sig(bp))
    if min(changed.values())==0:
        write(d/"readiness-rejected.json",dict(reason="no changed trajectory on one panel"));return
    training=set();games=0
    for pattern in ("train-*.json","games[0-9]*.json"):
        for fp in d.glob(pattern):
            entries=read(fp)
            if isinstance(entries,list):
                for row in entries:
                    if isinstance(row,dict) and "seed" in row:training.add(row["seed"]);games+=1
    assert games>0 and not training&tested
    for fp in st.rglob("protocol.json"):
        if fp.parent==d or not (fp.parent/"candidate.json").exists():continue
        other=read(fp.parent/"candidate.json")
        if sha(encode(other))==h or ("blue_relay" in p and route_key(other)==route_key(p)):
            write(d/"readiness-rejected.json",dict(reason="identical policy already examined",previous=fp.relative_to(ROOT).as_posix()));return
    receipt=dict(decision=sig(d/"decision.json"),candidate=h,source=sig(__file__),plan=sig(d/"plan.json"),
             changed_A=changed["A"],changed_B=changed["B"],training_games=games,training_seeds=len(training),
             panels=checks,rule="existing absolute criterion: A and B >=60%, positive paired A and positive pooled A+B, materially changed training policy")
    r=d/"readiness.json"
    if r.exists():assert read(r)==receipt
    else:write(r,receipt)
    assert verified(d,read(d/"decision.json"))
    print("Absolute readiness",back,n,a["wins"],a["n"],b["wins"],b["n"],changed,flush=True)
    qualify(back,n,d.name,actual)


if __name__=="__main__":examine(sys.argv[1],int(sys.argv[2]),sys.argv[3])
