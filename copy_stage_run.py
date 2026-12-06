"""Play a passed Plasma stake on the existing detached profile and seal a verified win."""
import argparse
import json
import time
from contextlib import contextmanager

from az_campaign import read, sig, write
from copy_curriculum import registry, source_unchanged
from copy_play import NativePlayer, brief
import copy_session as session
from ladder_store import capture, encode, put


def record(path, event):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")


@contextmanager
def controller_lock():
    import msvcrt
    lock=session.R/"controller.lock"
    with lock.open("a+b") as stream:
        if stream.seek(0,2)==0:
            stream.write(b"1");stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def play(stake, back="b_plasma", repeat_gold=False):
    with controller_lock():
        return play_locked(stake,back,repeat_gold)


def play_locked(stake, back, repeat_gold=False):
    from achievement_decks import inventory, stage_path
    from achievement_gate import certified
    from achievement_native import DeckPlayer
    s, _ = registry()
    assert source_unchanged()
    initial_wins = inventory()
    bridge = {f: sig(session.ROOT / f) for f in
              ("copy_stage_run.py", "copy_play.py", "copy_score.py", "copy_session.py",
               "copy_hook.lua", "native_visible.lua", "native_visible.py", "copy_shop.py",
               "achievement_native.py","native_deck_view.lua","native_public_build.py","native_hand_preview.py",
               ".runtime/balatro_visible_preview.pyd","achievement_gate.py","native_market_preview.py",
               ".runtime/balatro_market_preview.pyd", "native_candidates.py", ".runtime/balatro_candidate_preview.pyd",
               "native_history.py")}
    if repeat_gold:
        assert back != "b_plasma" and stake == 8 and initial_wins.get(back,{}).get(8,0)>0
        st=stage_path(back,8)
        preexisting=back=="b_checkered" and not (st/"native-win.json").is_file()
        if preexisting:
            from specialist_exam import gold_certificate
            count, model, qualification=gold_certificate()
        else:count, model, qualification = certified(back,8)
        assert count>=24
        protocol=read(qualification/"protocol.json");h=protocol["sha256"]
        if not preexisting:assert read(st/"native-win.json")["candidate_sha256"]==h
        if "gold_phases" in model:
            from gold_phase_route import NativeGoldPhases
            actor=NativeGoldPhases(model)
            bridge["gold_phase_route.py"]=sig(session.ROOT/"gold_phase_route.py")
        elif "blue_relay" in model:
            from blue_relay import NativeRelay
            actor=NativeRelay(model)
            bridge["blue_relay.py"]=sig(session.ROOT/"blue_relay.py")
        else:actor=DeckPlayer(model)
        directory=st/"gold-replays"/f"win-{initial_wins[back][8]+1:04}"
        assert not (directory/"receipt.json").exists()
    elif back == "b_plasma":
        st = s.stage(stake)
        h = read(st / "protocol.json")["candidate_sha256"]
        s.authorize_native(stake, h)
        assert not (st / "frozen").exists()
        before = read(st / "before/manifest.json")
        assert s.inventory()["plasma_wins"] == before["inventory"]["plasma_wins"]
        model = read(st / "candidate")
        if "plasma_phases" in model:
            from plasma_phases import NativePhases
            actor=NativePhases(model)
            bridge["plasma_phases.py"]=sig(session.ROOT/"plasma_phases.py")
        else:actor = NativePlayer(model)
        directory = session.OUT / f"stake-{stake}-native"
    else:
        st = stage_path(back, stake)
        count, model, qualification = certified(back,stake)
        assert count >= 24 and not (st / "native-win.json").exists()
        protocol = read(qualification / "protocol.json")
        h = protocol["sha256"]
        assert initial_wins.get(back, {}) == {int(k):v for k,v in protocol["before_wins"].items()}
        if "blue_relay" in model:
            from blue_relay import NativeRelay
            actor=NativeRelay(model)
            bridge["blue_relay.py"]=sig(session.ROOT/"blue_relay.py")
            for e in model["blue_relay"]["experts"]:bridge[e["file"]]=e["hash"]
        else:actor = DeckPlayer(model)
        directory = st / "native"
    if "blue_value" in model:
        bridge["blue_build_value.py"]=sig(session.ROOT/"blue_build_value.py")
        bridge[model["blue_value"]["file"]]=model["blue_value"]["weight"]
    composite=None
    if "purple_combine" in model:
        from purple_combine import Composite
        composite=Composite(model)
        bridge["purple_combine.py"]=sig(session.ROOT/"purple_combine.py")
        for part in model["purple_combine"]["components"]:bridge[part["file"]]=part["hash"]
    exchange=None
    if "purple_swap" in model:
        from purple_swap_policy import Exchanges
        exchange=Exchanges(model)
        for part in ("purple_swap_policy.py","purple_exchange_probe.py","purple_public_shop.py",".runtime/balatro_purple_shop.pyd"):
            bridge[part]=sig(session.ROOT/part)
    market_search=None
    if "purple_search" in model:
        from purple_public_policy import ConfirmedSearch
        market_search=ConfirmedSearch(model)
        for part in ("purple_public_policy.py","purple_shop_search.py","purple_public_shop.py",".runtime/balatro_purple_shop.pyd"):
            bridge[part]=sig(session.ROOT/part)
    farm=None
    if "purple_farm" in model:
        from purple_farm import Hands
        farm=Hands(model)
        bridge["purple_farm.py"]=sig(session.ROOT/"purple_farm.py")
    tag_move=None
    if "purple_first_tag" in model:
        from purple_first_tag import native as tag_move
        bridge["purple_first_tag.py"]=sig(session.ROOT/"purple_first_tag.py")
    planet_plan=None
    if "purple_planets" in model:
        from purple_planets import PlanetPlan
        planet_plan=PlanetPlan(model)
        bridge["purple_planets.py"]=sig(session.ROOT/"purple_planets.py")
    lineup=None
    if "plasma_growth" in model:
        from plasma_growth import Growth,FIT
        lineup=Growth(model)
        bridge["plasma_growth.py"]=sig(session.ROOT/"plasma_growth.py")
        bridge[FIT.relative_to(session.ROOT).as_posix()]=model["plasma_growth"]["fit"]
    elif "blue_trade" in model:
        from blue_lineup_trade import Trader
        lineup=Trader(model)
        bridge["blue_lineup_trade.py"]=sig(session.ROOT/"blue_lineup_trade.py")
    draw_equity=None
    if "blue_draw" in model:
        from blue_draw_equity import Draw
        draw_equity=Draw(model)
        bridge["blue_draw_equity.py"]=sig(session.ROOT/"blue_draw_equity.py")
        bridge[".runtime/balatro_blue_draw.pyd"]=model["blue_draw"]["calculator"]
    hand_order=None
    if "blue_hand_order" in model:
        from blue_hand_order import Adviser
        hand_order=Adviser(model)
        bridge["blue_hand_order.py"]=sig(session.ROOT/"blue_hand_order.py")
    combat_guard=None
    if "public_guard" in model:
        from ordinary_public_guard import Guard
        combat_guard=Guard(model)
        bridge["ordinary_public_guard.py"]=sig(session.ROOT/"ordinary_public_guard.py")
    risk_shop=None
    if "blue_opening" in model:
        from blue_opening import NativeOpening
        risk_shop=NativeOpening(model)
        bridge["blue_opening.py"]=sig(session.ROOT/"blue_opening.py")
        bridge[model["blue_opening"]["file"]]=model["blue_opening"]["hash"]
    elif "paired_spend" in model:
        from paired_shop_value import NativeConditional
        risk_shop=NativeConditional(model)
        bridge["paired_shop_value.py"]=sig(session.ROOT/"paired_shop_value.py")
        bridge["shop_loss_risk.py"]=sig(session.ROOT/"shop_loss_risk.py")
    elif "shop_risk" in model:
        from shop_loss_risk import NativeShopping
        risk_shop=NativeShopping(model)
        bridge["shop_loss_risk.py"]=sig(session.ROOT/"shop_loss_risk.py")
    guide=None
    if any(k in model for k in ("market_student","shop_pairs","adaptive_market")):
        from native_teacher import NativeTeacher
        guide=NativeTeacher(model)
        bridge["native_teacher.py"]=sig(session.ROOT/"native_teacher.py")
        bridge["market_student.py"]=sig(session.ROOT/"market_student.py")
        if "adaptive_market" in model:
            bridge["successor_market_fit.py"]=sig(session.ROOT/"successor_market_fit.py")
            for spec in model["adaptive_market"]["experts"]:bridge[spec["file"]]=spec["weight"]
        elif "shop_pairs" in model:
            from gold_shop_pairs import TEACHER
            bridge["gold_shop_pairs.py"]=sig(session.ROOT/"gold_shop_pairs.py")
            bridge[TEACHER.relative_to(session.ROOT).as_posix()]=model["shop_pairs"]["teacher"]
        else:bridge[model["market_student"]["file"]]=model["market_student"]["weight"]
    if "phase_choices" in model:
        bridge["achievement_phase_policy.py"]=sig(session.ROOT/"achievement_phase_policy.py")
    if "vote_rules" in model:
        bridge["achievement_vote.py"]=sig(session.ROOT/"achievement_vote.py")
    directory.mkdir(parents=True,exist_ok=True)
    if stake == 8:
        from gold_collection import sticker_counts
        sticker_start = directory / "gold-jokers-before.json"
        if not sticker_start.exists():
            write(sticker_start, sticker_counts())
    log = directory / "actions.jsonl"
    pending=directory/"pending-action.json"
    attempt = 1
    last=None
    if log.exists():
        with log.open(encoding="utf8") as stream:
            last = None
            for line in stream:
                last = json.loads(line)
            if last:
                attempt = last["attempt"] + int(last.get("terminal") == "lost")
    if session.live():
        pid = read(session.pidfile())
        assert (pid["stake"], pid["back"]) == (stake, back)
        _,mail=session.target()
        if (mail/"ready").is_file() or (mail/"request").is_file():
            v=session.receive(90)
            assert v.get("deck")==back and v.get("stake")==stake
            if last and "state" in last:
                assert v["serial"] in (last["state"]["serial"],last["state"]["serial"]+1)
            ev=dict(attempt=attempt,recovered_existing_reply=True,state=brief(v))
            if pending.is_file():ev["issued"]=read(pending)
            record(log,ev)
        elif pending.is_file():
            try:v=session.receive(4)
            except RuntimeError as err:
                if "no stable reply" not in str(err) or not session.live():raise
                v=session.call("state")
        else:v=session.call("state")
        if pending.is_file():
            action=read(pending)
            assert v.get("deck")==back and v.get("stake")==stake
            assert v["serial"] in (action["previous"]["serial"],action["previous"]["serial"]+1)
            record(log,dict(attempt=attempt,reconciled_intent=action,accepted=v["serial"]>action["previous"]["serial"],state=brief(v)))
            pending.unlink()
    else:
        session.launch(stake, back, hand_drag=hand_order is not None)
        assert session.call("achievements")["steam_ok"]
        v = session.call("start_stage", 75)
    record(directory/"controller-segments.jsonl",dict(attempt=attempt,serial=v["serial"],bridge=bridge))
    platform = session.call("achievements")
    assert platform["steam_ok"], "native Steam account unavailable"
    if not (directory / "platform-before.json").exists():
        write(directory / "platform-before.json", platform)
    print("Native", stake, "attempt", attempt, brief(v), flush=True)
    actions = 0
    while True:
        assert v["deck"] == back and v["stake"] == stake
        terminal = v.get("terminal")
        if terminal:
            record(log, dict(attempt=attempt, terminal=terminal, state=brief(v)))
            print("Native terminal", attempt, terminal, brief(v), flush=True)
            if terminal == "won":
                break
            assert terminal == "lost"
            v = session.call("new_after_loss", 75)
            attempt += 1
            if composite is not None:composite=Composite(model)
            if exchange is not None:exchange.clear()
            if market_search is not None:market_search.clear()
            if farm is not None:farm.used.clear();farm.follow.clear()
            if planet_plan is not None:planet_plan.counts.clear()
            if lineup is not None:lineup.clear()
            if draw_equity is not None:draw_equity.seen.clear()
            if hand_order is not None:hand_order.waiting.clear()
            if risk_shop is not None:risk_shop.fresh()
            if guide is not None:guide.adviser.used.clear()
            if back=="b_plasma" and "plasma_phases" in model:actor.fresh()
            elif back == "b_plasma":
                actor.commit = None
                actor.stone = actor.collection_done
                if actor.shop_advisor:
                    actor.shop_advisor.pending.clear()
                if actor.rescue:
                    actor.rescue.pending=None;actor.rescue.last=None
                actor.kicker_mark=None
            record(log, dict(attempt=attempt, fresh_after_loss=True, state=brief(v)))
            continue
        policy_view=dict(v,legal=[code for code in v["legal"] if not code.startswith("move_hand ")]) if hand_order else v
        action, why = actor.act(policy_view)
        if guide is not None:action,why=guide.act(policy_view,action,why)
        if risk_shop is not None:action,why=risk_shop.act(v,action,why)
        if combat_guard is not None:action,why=combat_guard.native(v,action,why)
        if hand_order is not None:action,why=hand_order.native(v,action,why)
        if tag_move is not None:action,why=tag_move(model,v,action,why)
        if planet_plan is not None:action,why=planet_plan.native(v,action,why)
        if lineup is not None:action,why=lineup.native(v,action,why)
        if draw_equity is not None:action,why=draw_equity.native(v,action,why)
        if composite is not None:action,why=composite.native(v,action,why)
        if exchange is not None:action,why=exchange.native(v,action,why)
        if market_search is not None:action,why=market_search.native(v,action,why)
        if farm is not None:action,why=farm.native(v,action,why)
        previous = brief(v)
        write(pending,dict(attempt=attempt,action=action,why=why,previous=previous))
        v = session.call("act " + action, 75)
        event=dict(attempt=attempt, action=action, why=why, previous=previous, state=brief(v))
        if action=="select" or v.get("terminal"):
            event["jokers"]=[c.get("key","hidden") for c in (v.get("jokers") or [])]
        record(log,event)
        pending.unlink()
        actions += 1
        if actions % 50 == 0 or previous["ante"] != v["ante"]:
            print("Native", stake, attempt, actions, brief(v), flush=True)
    write(directory / "terminal.json", v)
    after_platform = session.call("achievements")
    assert after_platform["steam_ok"]
    write(directory / "platform-after.json", after_platform)
    session.stop()
    time.sleep(.4)
    assert not session.live() and source_unchanged()
    after = capture(s.src)[1]
    counts = initial_wins.setdefault(back, {})
    counts[stake] = counts.get(stake, 0) + 1
    assert inventory() == initial_wins
    proof = dict(candidate_sha256=h, back=back, stake=stake, attempt=attempt, terminal=brief(v),
                 exact_stake_counts=[counts[stake]-1,counts[stake]],
                 native=after, original_verified=True, target="detached_native_slot1",
                 bridge=bridge)
    if stake == 8:
        previous, current = read(sticker_start), sticker_counts()
        for key, old in previous.items():
            assert current.get(key,0) >= old
        new = sorted(k for k, value in current.items() if value and not previous.get(k))
        proof["gold_jokers"] = dict(before=sum(bool(n) for n in previous.values()),
                                   after=sum(bool(n) for n in current.values()),new=new,
                                   credited={k:v-previous.get(k,0) for k,v in current.items()
                                             if v>previous.get(k,0)})
        write(directory/"gold-jokers-after.json",current)
    if repeat_gold:
        proof["qualification"]=qualification.relative_to(session.ROOT).as_posix()
        put(directory/"receipt.json",encode(proof))
        print("Verified native gold replay",back,proof["gold_jokers"],flush=True)
        return
    if back != "b_plasma":
        put(st / "native-win.json", encode(proof))
        print("Verified native", back, stake, "wins now", counts[stake], flush=True)
        return
    put(st / "native-proof.json", encode(proof))
    s.after(stake, h)
    sealed = s.freeze(stake, read(st / "gate-result.json"))
    write(directory / "receipt.json", sealed)
    print("Verified native win and frozen fork", sealed, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("stake", type=int, choices=range(1, 9))
    args.add_argument("--back", default="b_plasma")
    args.add_argument("--repeat-gold",action="store_true")
    options = args.parse_args()
    play(options.stake, options.back, options.repeat_gold)
