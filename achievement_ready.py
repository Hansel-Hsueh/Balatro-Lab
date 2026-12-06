"""Qualify an unexamined trained policy that meets the absolute target on both fixed studies."""
import argparse
from achievement_decks import inventory,stage_path
from az_campaign import read,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha


def verified(folder,decision):
    f=folder/"readiness.json"
    if not f.exists():return False
    r=read(f);k=int(decision["best"]);a=decision["first"][str(k)];b=decision.get("confirm")
    return bool(b and r["decision"]==sig(folder/"decision.json") and
                r["candidate"]==sha(encode(read(folder/f"candidate{k:02}.json"))) and
                r["training_games"]>0 and r["changed_A"]>0 and r["changed_B"]>0 and
                a["n"]==64 and b["n"]==80 and a["wins"]*5>=3*a["n"] and b["wins"]*5>=3*b["n"] and
                a["improved"]>a["lost"] and a["improved"]+b["improved"]>a["lost"]+b["lost"])


def examine(back,stake):
    from achievement_budget_gate import qualify
    from achievement_gate import certified
    from achievement_shared import ordinary
    st=stage_path(back,stake);d=st/"focused-1";prior=st/"shared-1"
    if not (d/"decision.json").exists() or (d/"gate.json").exists():return
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    old_choice=read(prior/"decision.json");decision=read(d/"decision.json");choice=decision["best"]
    if decision["qualified"] or decision.get("confirm") is None:return
    p=read(d/f"candidate{choice:02}.json");incumbent=read(prior/"candidate.json");h=sha(encode(p))
    assert p["focus_parent"]==sha(encode(incumbent))==read(prior/"protocol.json")["sha256"]
    assert p["lowrank"]!=incumbent["lowrank"]
    for file in st.glob("**/protocol.json"):
        if file!=d/"protocol.json":
            assert read(file)["sha256"]!=h,"candidate already received a formal sheet"
    results={};changed={};held=set()
    for label,expected in [("A",decision["first"][str(choice)]),("B",decision["confirm"])]:
        rows=read(d/f"held-{label}-{choice}.json")
        reference=read(prior/f"held-{label}-{old_choice['best']}.json")
        results[label]=paired(rows,reference);assert results[label]==expected
        tapes={r["seed"]:r["tape"] for r in reference}
        changed[label]=sum(r["tape"]!=tapes[r["seed"]] for r in rows)
        cohort=set(tapes);assert not cohort.intersection(held);held.update(cohort)
    a,b=results["A"],results["B"]
    if not (min(changed.values())>0 and a["improved"]>a["lost"] and
            a["wins"]*5>=3*a["n"] and b["wins"]*5>=3*b["n"] and
            a["improved"]+b["improved"]>a["lost"]+b["lost"]):return
    training=set();n=0
    for file in sorted(d.glob("games[0-9]*.json")):
        rows=read(file);n+=len(rows);training.update(r["seed"] for r in rows)
    assert training and not training.intersection(held)
    receipt=dict(candidate=h,decision=sig(d/"decision.json"),parent=p["focus_parent"],panels=results,
                 changed_A=changed["A"],changed_B=changed["B"],training_games=n,training_seeds=len(training),
                 rule="Each independent study >=60%, paired total positive, genuinely trained new weights, one formal sheet.")
    if (d/"readiness.json").exists():assert read(d/"readiness.json")==receipt
    else:write(d/"readiness.json",receipt)
    assert verified(d,decision)
    qualify(back,stake,folder="focused-1",alternative=ordinary)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();examine(a.back,a.stake)
