"""Train unfinished decks in natural order until the verified Blue Stake milestone."""
import time
from pathlib import Path
from achievement_decks import inventory,stage_path
from achievement_gate import certified
from az_campaign import read
from blue_priority import pending

GROUPS={"blue-build-1":("b_erratic","b_anaglyph"),"blue-build-2":("b_painted","b_abandoned"),
        "blue-build-3":("b_black","b_nebula"),
        "blue-hands-1":("b_black","b_nebula","b_anaglyph"),"blue-hands-2":("b_painted","b_erratic","b_abandoned"),
        "blue-relay-1":("b_nebula","b_black"),"blue-relay-2":("b_abandoned","b_anaglyph"),"blue-relay-3":("b_painted","b_erratic"),
        "blue-opening-1":("b_black","b_anaglyph","b_painted"),"blue-opening-2":("b_erratic","b_abandoned","b_nebula"),
        "blue-draw-1":("b_black","b_erratic","b_anaglyph"),"blue-draw-2":("b_nebula","b_abandoned","b_painted"),
        "blue-recovery-1":("b_painted","b_abandoned","b_nebula"),"blue-recovery-2":("b_black","b_anaglyph","b_erratic"),
        "blue-trade-1":("b_painted","b_erratic","b_nebula","b_abandoned","b_anaglyph","b_black"),
        "blue-follow-1":("b_painted","b_abandoned","b_nebula"),"blue-follow-2":("b_black","b_anaglyph","b_erratic"),
        "blue-benchmark-1":("b_abandoned","b_painted","b_black"),"blue-benchmark-2":("b_nebula","b_erratic","b_anaglyph")}


def work(lane,progress):
    family=lane.rsplit("-",1)[0]
    if family=="blue-follow":
        from blue_recovery_follow import generation
        jobs=[];left=pending(progress,5)
        for order,back in enumerate(GROUPS[lane]):
            if back not in left:continue
            stake=max(progress.get(back,{}),default=0)+1
            if stake>5:raise ValueError("exact Blue Stake receipt missing beyond stake 5")
            st=stage_path(back,stake)
            if not (st/"gate.json").exists() or certified(back,stake)[0]>=24:continue
            g=generation(st)
            if g:jobs.append((g,order,back,stake))
        if jobs:
            g,_,back,stake=min(jobs)
            return ["blue_recovery_follow.py",back,str(stake),str(g)],False
        return None,bool(left.intersection(GROUPS[lane]))
    script={"blue-build":"blue_build_value.py","blue-hands":"blue_hand_order.py","blue-relay":"blue_relay.py","blue-opening":"blue_opening.py","blue-draw":"blue_draw_equity.py","blue-recovery":"blue_recovery.py","blue-trade":"blue_lineup_trade.py","blue-benchmark":"blue_benchmark.py"}[family]
    left=pending(progress,5);waiting=False
    if family=="blue-opening":
        from blue_opening_fit import OUT
        if not (OUT/"values.json").exists():return None,bool(left)
    for back in GROUPS[lane]:
        if back not in left:continue
        stake=max(progress.get(back,{}),default=0)+1
        if stake>5:raise ValueError(f"Missing exact blue receipt for {back} above Blue Stake")
        st=stage_path(back,stake)
        if not (st/"gate.json").exists() or certified(back,stake)[0]>=24:
            waiting=True;continue
        base=read(st/"candidate.json")
        if "blue_trade" in base and family!="blue-trade":continue
        if family!="blue-recovery":
            if family!="blue-draw" and "blue_draw" in base:continue
            if family not in ("blue-opening","blue-draw") and "blue_opening" in base:continue
            if family!="blue-relay" and "blue_relay" in base:continue
            if family=="blue-build" and "blue_hand_order" in base:continue
        dest=st/(family+"-1");result=dest/"decision.json"
        if not result.exists() or (read(result)["qualified"] and not (dest/"summary.json").exists()):
            return [script,back,str(stake)],waiting
    return None,waiting


def commands(lane,start,hours):
    while time.monotonic()-start<hours*3600:
        job,waiting=work(lane,inventory())
        if job:yield job
        elif waiting:time.sleep(20)
        else:return
