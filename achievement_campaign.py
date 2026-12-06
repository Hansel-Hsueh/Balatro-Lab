"""Run already certified native milestones, one ordinary game instance at a time."""
import argparse
import subprocess
import sys
import time

from achievement_decks import BACKS, inventory, stage_path
from achievement_gate import certified
from az_campaign import read
from copy_curriculum import registry, source_unchanged
from copy_stage_run import play
from copy_session import live, target
from ladder_store import capture, _table


from blue_priority import permitted, pending


def next_qualified():
    s, _ = registry()
    progress = inventory()
    candidates = []
    plasma = max(progress["b_plasma"], default=0) + 1
    if 5 <= plasma <= 8 and permitted(progress,"b_plasma",plasma):
        stage = s.stage(plasma)
        if (stage / "gate-result.json").is_file() and s.gate_count(plasma) >= 24:
            candidates.append(("b_plasma", plasma))
    for back in sorted(BACKS, key=lambda k: -max(progress.get(k, {}), default=0)):
        stake = max(progress.get(back, {}), default=0) + 1
        if stake <= 8 and permitted(progress,back,stake) and (stage_path(back, stake) / "gate.json").is_file():
            count, _, _ = certified(back, stake)
            if count >= 24:
                candidates.append((back, stake))
    # Use an already qualified gold policy during gaps between first clears.
    # A deck that arrived with a pre-existing gold win has no such certificate.
    from gold_collection import sticker_counts
    if not pending(progress) and sum(bool(v) for v in sticker_counts().values()) < 150:
        repeats=[]
        for back in BACKS:
            st=stage_path(back,8)
            if back=="b_checkered" and progress.get(back,{}).get(8,0) and not (st/"native-win.json").is_file():
                from specialist_exam import gold_certificate
                preexisting=gold_certificate()
                if preexisting:repeats.append((len(list(st.glob("gold-replays/*/receipt.json"))),-preexisting[0],back))
            if progress.get(back,{}).get(8,0) and (st/"native-win.json").is_file():
                wins,_,_=certified(back,8)
                if wins>=24:
                    count=sum(1 for _ in st.glob("gold-replays/*/receipt.json"))
                    repeats.append((count,-wins,back))
        candidates.extend((back,8) for _,_,back in sorted(repeats))
    _, directory = target()
    save = capture(directory)[0]["1/save.jkr"]
    if save:
        data = _table(save)
        if not data["GAME"].get("won"):
            current = (data["BACK"]["key"], data["GAME"]["stake"])
            if current not in candidates:
                raise RuntimeError(f"Unfinished copy game at {current}; preserve its current decision")
            return current
    return candidates[0] if candidates else None


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--wins", type=int, default=6)
    q.add_argument("--idle-minutes", type=int, default=0)
    a = q.parse_args()
    assert 1 <= a.wins <= 120 and a.idle_minutes >= 0 and source_unchanged()
    for i in range(a.wins):
        if i==0 and live():
            from copy_session import pidfile
            pid=read(pidfile());which=(pid["back"],pid["stake"])
        else:
            which=next_qualified()
        idle_since=time.monotonic()
        while not which and time.monotonic()-idle_since < 60*a.idle_minutes:
            if all(max(wins,default=0)>=8 for wins in inventory().values()):
                break
            time.sleep(15)
            which=next_qualified()
        if not which:
            print("No completed qualifying panel available at this moment", flush=True)
            break
        back, stake = which
        print("Qualified native target", i+1, back, stake, flush=True)
        command=[sys.executable,"-u","copy_stage_run.py",str(stake),"--back",back]
        if back in BACKS and stake==8 and inventory().get(back,{}).get(8):
            command.append("--repeat-gold")
        for recovery in range(3):
            child=subprocess.run(command)
            if child.returncode==0:break
            _,mail=target()
            if not live() or (mail/"fatal").is_file() or recovery==2:
                child.check_returncode()
            time.sleep(1)
        subprocess.run([sys.executable,"achievement_progress.py"],check=True)
