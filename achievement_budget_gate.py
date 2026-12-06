"""One fresh qualification for the independently confirmed economic policy."""
import argparse
import secrets
from pathlib import Path
import numpy as np
from achievement_budget import match
from achievement_decks import stage_path, inventory, check_gate
from az_campaign import ROOT,az,read,write,sig
from copy_session import target
from ladder_finetune import deploy
from ladder_store import sha,encode,verdict


def qualify(back,stake,folder="budget-1",alternative=None):
    st=stage_path(back,stake);d=st/folder;choice=read(d/"decision.json")
    if folder.startswith("purple-confirm-"):
        from purple_confirmation import verified as confirmation_verified
        assert confirmation_verified(d)
    if folder=="purple-selection-1":
        from purple_selection import verified as selection_verified
        assert selection_verified(d)
    if folder.startswith("purple-committee-"):
        from purple_committee import verified as committee_verified
        assert committee_verified(d)
    elif folder.startswith("purple-absolute-"):
        from purple_absolute import verified as absolute_verified
        assert absolute_verified(d)
    elif folder.startswith("purple-voter-"):
        from purple_voter import verified as voter_verified
        assert voter_verified(d)
    elif folder=="blue-benchmark-1":
        from blue_benchmark import verified as benchmark_verified
        assert benchmark_verified(d)
    elif choice.get("absolute_target"):
        a=choice["first"][str(choice["best"])];b=choice["confirm"]
        assert choice["selection_plan"]==sig(d/"plan.json")
        assert a["n"]==64 and b["n"]==80 and a["wins"]*5>=3*a["n"] and b["wins"]*5>=3*b["n"]
        assert a["wins"]+b["wins"]>a["baseline"]+b["baseline"]
    elif choice["qualified"]:
        assert choice["confirm"]["improved"]>choice["confirm"]["lost"]
    else:
        from achievement_ready import verified
        assert verified(d,choice)
    gains=choice["first"][str(choice["best"])]
    if folder!="blue-benchmark-1" and not folder.startswith(("purple-voter-","purple-absolute-","purple-committee-")):assert gains["improved"]>gains["lost"]
    count,base=check_gate(back,stake);assert count<24
    p=read(d/f'candidate{choice["best"]:02}.json');h=sha(encode(p))
    assert p["initial_attempt"]==sha(encode(base))
    if "blue_average" in p:assert p["blue_average"]==sig(ROOT/"blue_average.py")
    if "vote_tuning" in p:assert p["vote_tuning"]==sig(ROOT/"vote_preference_fit.py")
    if "spend_backbone_source" in p:assert p["spend_backbone_source"]==sig(ROOT/"budget_backbone_fit.py")
    if "successor_source" in p:assert p["successor_source"]==sig(ROOT/"inherited_phase.py")
    if choice.get("absolute_target"):
        for earlier in st.rglob("protocol.json"):
            if earlier!=d/"protocol.json":
                assert read(earlier)["sha256"]!=h
    if alternative is None:
        assert p["budget_source"]==sig(ROOT/"achievement_budget.py")
    elif "purple_combine" in p:
        from purple_combine import validate
        validate(p)
    elif "purple_swap" in p:
        from purple_swap_policy import validate
        validate(p)
    elif "purple_search" in p:
        from purple_public_policy import validate
        validate(p)
    elif "purple_farm" in p:
        from purple_farm import validate
        validate(p)
    elif "purple_first_tag" in p:
        from purple_first_tag import validate
        validate(p)
    elif "purple_planets" in p:
        from purple_planets import validate
        validate(p)
    elif "blue_trade" in p:
        from blue_lineup_trade import validate
        validate(p)
    elif "recovery_source" in p:
        assert p["recovery_source"]==sig(ROOT/"blue_recovery.py")
    elif "blue_draw" in p:
        from blue_draw_equity import validate
        validate(p)
    elif "blue_opening" in p:
        from blue_opening import validate
        validate(p)
    elif "blue_relay" in p:
        from blue_relay import validate
        validate(p)
    elif "blue_hand_order" in p:
        from blue_hand_order import validate
        validate(p)
    elif "blue_value" in p:
        from blue_build_value import validate
        validate(p)
    elif "public_guard" in p:
        from ordinary_public_guard import validate
        validate(p)
    elif "successor_backbone" in p:
        from successor_backbone import validate
        validate(p)
    elif "adaptive_market" in p:
        from successor_market_fit import validate
        validate(p)
    elif "vote_rules" in p:
        from achievement_vote import validate
        validate(p)
    elif "economic_transfer" in p:
        from economic_transfer import validate
        validate(p)
    elif "market_student" in p:
        from market_assess import validate
        validate(p)
    elif "phase_choices" in p:
        from achievement_phase_policy import validate
        validate(p)
    elif "joint_source" in p:
        assert p["joint_source"]==sig(ROOT/"achievement_shared.py")
        if "focus_source" in p:
            assert p["focus_source"]==sig(ROOT/"achievement_focus.py")
            assert p["focus_parent"]==sha(encode(read(st/"shared-1/candidate.json")))
    elif "tag_weights" in p:
        assert p["tag_source"]==sig(ROOT/"achievement_skip.py")
    else:
        from achievement_tactics import fingerprint
        assert p["tactical_source"]==fingerprint()
    protocol=d/"protocol.json"
    if not protocol.exists():
        used=set()
        for path in [ROOT/"runs/achievement-decks",ROOT/".runtime/copy60/ladder",ROOT/".runtime/ladder_private"]:
            for f in path.rglob("protocol.json"):used.update(read(f).get("seeds",[]))
        if "purple_search" in p or "purple_swap" in p:
            from purple_branch_fit import OUT as search_training
            used.update(read(search_training/"fit.json")["training_seeds"])
        if "blue_value" in p:
            used.update(read(ROOT/p["blue_value"]["file"])["training_seeds"])
        if "blue_opening" in p:
            from blue_opening_fit import ANTE_FIT
            used.update(read(ROOT/p["blue_opening"]["file"])["training_seeds"])
            used.update(read(ANTE_FIT/"values.json")["training_seeds"])
        if "blue_trade" in p:
            from blue_lineup_trade import FIT
            used.update(read(FIT/"values.json")["training_seeds"])
        if d.name.startswith("blue-recovery-"):used.update(read(d/"positions.json")["training_seeds"])
        if d.name.startswith("blue-recovery-") and (d/"prior-seeds.json").exists():used.update(read(d/"prior-seeds.json"))
        if folder.startswith(("purple-recovery-","purple-confirm-","purple-absolute-","purple-committee-","purple-combine-")):used.update(read(d/"prior-seeds.json"))
        if folder in ("blue-benchmark-1","purple-selection-1") or folder.startswith("blue-swa-fusion-"):used.update(read(d/"prior-seeds.json"))
        if d.name.startswith("blue-confirm-"):
            plan=read(d/"plan.json");assert plan["source"]==sig(ROOT/"blue_confirmation.py") and plan["sha"]==h
            used.update(read(d/"prior-seeds.json"))
        for path in [d,st]:
            for pattern in ("train-*.json","games*.json","dev-*.json","held-*.json","baseline-*.json","confirm.json"):
                for f in path.glob(pattern):
                    evidence=read(f)
                    if isinstance(evidence,list):
                        used.update(r["seed"] for r in evidence if isinstance(r,dict) and "seed" in r)
                    elif isinstance(evidence,dict):used.update(evidence.get("seeds",[]))
        cohort=set()
        while len(cohort)<40:
            seed="".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
            if seed not in used:cohort.add(seed)
        write(d/"candidate.json",p)
        write(protocol,dict(sha256=h,back=back,stake=stake,seeds=sorted(cohort),minimum=24,
                            identity=target()[0]["identity"],before_wins=inventory().get(back,{})))
    prot=read(protocol);assert prot["sha256"]==h and prot["identity"]==target()[0]["identity"]
    ss=prot["seeds"];assert len(ss)==len(set(ss))==40
    if not (d/"gate.json").exists():
        if alternative is None:
            m,c=deploy(p);rows=match(m,c,p,ss,[p["budget"]],np.zeros(len(ss),int),False)
        else:rows=alternative(p,ss)
        assert set(ss)=={r["seed"] for r in rows}
        for r in rows:
            g=az.Game(r["seed"],back,stake,False)
            for ac in r["tape"]:g.step(ac)
            assert g.is_terminal() and g.run_won==bool(verdict(r["proof"]))==bool(r["win"])
            assert g.chips==r["proof"]["score"] and g.ante==r["proof"]["after_ante"]
            r["replayed"]=True
        write(d/"gate.json",rows)
    wins=sum(r["win"] for r in read(d/"gate.json"))
    write(d/"summary.json",dict(back=back,stake=stake,wins=wins,n=40,minimum=24,
                                replayed=40,candidate_sha256=h))
    print("Economic policy formal",back,stake,wins,"/40",flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int)
    a=q.parse_args();qualify(a.back,a.stake)
