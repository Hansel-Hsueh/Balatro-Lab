"""Verify issued all-deck qualifications without replacing a failed original panel."""
from achievement_decks import check_gate, stage_path
from az_campaign import ROOT, SHA, az, read, sig
from ladder_store import encode, sha, verdict


def certified(back,stake):
    stage=stage_path(back,stake)
    base_wins,base=check_gate(back,stake)
    receipt=stage/"native-win.json"
    played=read(receipt)["candidate_sha256"] if receipt.is_file() else None
    if base_wins>=24:
        if "blue_average" in base:assert base["blue_average"]==sig(ROOT/"blue_average.py")
        if "purple_combine" in base:
            from purple_combine import validate
            validate(base)
        if "purple_swap" in base:
            from purple_swap_policy import validate
            validate(base)
        if "purple_search" in base:
            from purple_public_policy import validate
            validate(base)
        if "purple_farm" in base:
            from purple_farm import validate
            validate(base)
        if "purple_first_tag" in base:
            from purple_first_tag import validate
            validate(base)
        if "purple_planets" in base:
            from purple_planets import validate
            validate(base)
        if "blue_trade" in base:
            from blue_lineup_trade import validate
            validate(base)
        if "recovery_source" in base:assert base["recovery_source"]==sig(ROOT/"blue_recovery.py")
        if "blue_draw" in base:
            from blue_draw_equity import validate
            validate(base)
        if "blue_opening" in base:
            from blue_opening import validate
            validate(base)
        if "blue_relay" in base:
            from blue_relay import validate
            validate(base)
        if "blue_hand_order" in base:
            from blue_hand_order import validate
            validate(base)
        if "blue_value" in base:
            from blue_build_value import validate
            validate(base)
        if "public_guard" in base:
            from ordinary_public_guard import validate
            validate(base)
        if "spend_backbone_source" in base:assert base["spend_backbone_source"]==sig(ROOT/"budget_backbone_fit.py")
        if "successor_backbone" in base:
            from successor_backbone import validate
            validate(base)
        if "adaptive_market" in base:
            from successor_market_fit import validate
            validate(base)
        if "vote_rules" in base:
            from achievement_vote import validate
            validate(base)
        if "successor_source" in base:assert base["successor_source"]==sig(ROOT/"inherited_phase.py")
        if "economic_transfer" in base:
            from economic_transfer import validate
            validate(base)
        if "market_student" in base:
            from market_assess import validate
            validate(base)
        if "phase_choices" in base:
            from achievement_phase_policy import validate
            validate(base)
        if "tag_weights" in base:
            assert base["tag_source"]==sig(ROOT/"achievement_skip.py")
        if "joint_source" in base:
            assert base["joint_source"]==sig(ROOT/"achievement_shared.py")
        if "focus_source" in base:
            assert base["focus_source"]==sig(ROOT/"achievement_focus.py")
        if base.get("round_policy"):
            from achievement_tactics import fingerprint
            assert base["tactical_source"]==fingerprint()
        return base_wins,base,stage
    for trial in sorted([*stage.glob("specialist-*"),*stage.glob("budget-*"),*stage.glob("round-search-*"),
                         *stage.glob("tag-*"),*stage.glob("shared-*"),*stage.glob("focused-*"),*stage.glob("phase-*"),
                         *stage.glob("teacher-shop-*"),*stage.glob("econ-transfer-*"),*stage.glob("vote-*"),*stage.glob("adaptive-shop-*"),
                         *stage.glob("next-backbone-*"),*stage.glob("public-guard-*"),*stage.glob("blue-build-*"),*stage.glob("blue-hands-*"),*stage.glob("blue-confirm-*"),*stage.glob("blue-relay-*"),*stage.glob("blue-opening-*"),*stage.glob("blue-draw-*"),*stage.glob("blue-recovery-*"),*stage.glob("blue-swa-*"),*stage.glob("blue-trade-*"),*stage.glob("blue-benchmark-*"),*stage.glob("purple-absolute-*"),*stage.glob("purple-confirm-*"),*stage.glob("purple-committee-*"),*stage.glob("purple-voter-*"),*stage.glob("purple-combine-*"),*stage.glob("purple-swap-*"),*stage.glob("purple-search-*"),*stage.glob("purple-farm-*"),*stage.glob("purple-first-tag-*"),*stage.glob("purple-planets-*"),*stage.glob("purple-selection-*"),*stage.glob("purple-relay-*"),*stage.glob("purple-recovery-*")]):
        if not (trial/"gate.json").is_file():
            continue
        decision=read(trial/"decision.json")
        if trial.name.startswith("purple-committee-"):
            from purple_committee import verified as committee_verified
            assert committee_verified(trial)
        if trial.name.startswith("purple-voter-"):
            from purple_voter import verified as voter_verified
            assert voter_verified(trial)
        if trial.name.startswith("purple-absolute-"):
            from purple_absolute import verified as absolute_verified
            assert absolute_verified(trial)
        if trial.name.startswith("purple-confirm-"):
            from purple_confirmation import verified as confirmation_verified
            assert confirmation_verified(trial)
        if trial.name=="purple-selection-1":
            from purple_selection import verified as selection_verified
            assert selection_verified(trial)
        if trial.name=="blue-benchmark-1":
            from blue_benchmark import verified as benchmark_verified
            assert benchmark_verified(trial)
        if not decision["qualified"]:
            from achievement_ready import verified
            if not verified(trial,decision):continue
        p=read(trial/"candidate.json")
        protocol=read(trial/"protocol.json")
        rows=read(trial/"gate.json")
        assert p["initial_attempt"]==sha(encode(base)) and p["backbone"]==SHA
        if "blue_value" in p:
            from blue_build_value import validate
            validate(p)
        if "blue_average" in p:assert p["blue_average"]==sig(ROOT/"blue_average.py")
        if "vote_tuning" in p:assert p["vote_tuning"]==sig(ROOT/"vote_preference_fit.py")
        if "spend_backbone_source" in p:assert p["spend_backbone_source"]==sig(ROOT/"budget_backbone_fit.py")
        if "successor_source" in p:assert p["successor_source"]==sig(ROOT/"inherited_phase.py")
        if "focus_source" in p:
            assert p["focus_source"]==sig(ROOT/"achievement_focus.py")
            assert p["focus_parent"]==sha(encode(read(stage/"shared-1/candidate.json")))
        if "purple_combine" in p:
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
            if "budget" in p:assert p["budget_source"]==sig(ROOT/"achievement_budget.py")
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
        elif "tag_weights" in p:
            assert p["tag_source"]==sig(ROOT/"achievement_skip.py")
        elif "round_policy" in p:
            from achievement_tactics import fingerprint
            assert p["tactical_source"]==fingerprint()
        elif "blue_value" in p:
            pass
        elif "budget" in p:
            assert p["budget_source"]==sig(ROOT/"achievement_budget.py")
        else:
            assert p["specialist_source"]==sig(ROOT/"achievement_specialist.py")
        assert p["engine"]==sig(az.__file__) and p["back"]==back and p["stake"]==stake
        assert protocol["sha256"]==sha(encode(p)) and protocol["minimum"]==24
        assert protocol["back"]==back and protocol["stake"]==stake
        cohort=protocol["seeds"]
        assert len(rows)==len(cohort)==len(set(cohort))==40 and {r["seed"] for r in rows}==set(cohort)
        for r in rows:
            assert r["back"]==back and r["stake"]==stake and not r["error"] and not r["truncated"]
            assert r["replayed"] and r["win"]==verdict(r["proof"])
        wins=sum(r["win"] for r in rows)
        if wins>=24 and (played is None or played==protocol["sha256"]):
            return wins,p,trial
    return base_wins,base,stage
