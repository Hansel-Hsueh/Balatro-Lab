"""Work through naturally available failed stakes. Each new candidate must improve on two panels."""
import argparse
import subprocess
import sys
import time
from achievement_decks import inventory,stage_path,BACKS
from az_campaign import read
from achievement_budget_gate import qualify


def next_case():
    choices=[]
    for back,counts in inventory().items():
        stake=max(counts,default=0)+1
        if back not in BACKS or stake>8:continue
        st=stage_path(back,stake);summary=st/"summary.json";d=st/"budget-1"
        if not summary.is_file() or read(summary)["wins"]>=24:continue
        if (d/"decision.json").is_file():
            if (d/"gate.json").exists() or not read(d/"decision.json")["qualified"]:continue
            choices.append((-999,back,stake))
        elif not (d/"plan.json").exists():
            # Advancing the furthest cleared decks gets more gold-sticker opportunities.
            choices.append((-4*stake-read(summary)["wins"],back,stake))
    return min(choices) if choices else None


if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("--count",type=int,default=4)
    a=args.parse_args();completed=0;idle=time.monotonic()
    while completed<a.count:
        todo=next_case()
        if not todo:
            if time.monotonic()-idle>1500:break
            time.sleep(12);continue
        _,back,stake=todo;d=stage_path(back,stake)/"budget-1"
        if not (d/"decision.json").is_file():
            subprocess.run([sys.executable,"-u","achievement_budget.py",back,str(stake),"--rounds","14"],check=True)
        if read(d/"decision.json")["qualified"]:qualify(back,stake)
        completed+=1;idle=time.monotonic()
