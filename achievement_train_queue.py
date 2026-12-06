"""Qualify naturally unlocked next stakes while the native campaign plays the current copy."""
import argparse
import subprocess
import sys
import time

from achievement_decks import BACKS, inventory, run, stage_path
from achievement_transfer import transferred,next_gate


from blue_priority import permitted


def next_target():
    progress = inventory()
    available = []
    for back in BACKS:
        stake = max(progress.get(back, {}), default=0) + 1
        if stake > 8 or not permitted(progress,back,stake):
            continue
        stage = stage_path(back, stake)
        if not (stage / "gate.json").is_file():
            available.append((stake, back))
    return min(available) if available else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--idle-minutes", type=int, default=20)
    parser.add_argument("--stage",nargs=2,metavar=("BACK","STAKE"))
    args = parser.parse_args()
    if args.stage:
        back, raw_stake = args.stage
        stake=int(raw_stake)
        assert back in BACKS and 1<=stake<=8
        parent=transferred(back,stake)
        if parent is None:
            run(back,stake,f"COPY-DECK-{back}-{stake}-FIRST")
        else:
            next_gate(back,stake,parent)
        sys.exit(0)
    done = 0
    idle_since = time.monotonic()
    while done < args.count:
        choice = next_target()
        if choice is None:
            if time.monotonic() - idle_since >= args.idle_minutes*60:
                break
            time.sleep(15)
            continue
        stake, back = choice
        subprocess.run([sys.executable,"-u","achievement_train_queue.py","--stage",back,str(stake)],check=True)
        done += 1
        idle_since = time.monotonic()
        print("Completed qualification panels", done, flush=True)
