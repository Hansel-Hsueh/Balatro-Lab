"""Continue unplayed stake studies in the detached campaign using persistent checkpoints."""
import argparse
from datetime import datetime
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
STATE=ROOT/".runtime/copy60"
STAGES=ROOT/"runs/achievement-decks"
LAB=ROOT/"runs/achievement-training/teacher-markets"
TASKS={
    "backbone":[("b_magic",6),("b_painted",4),("b_black",3),("b_ghost",5),("b_nebula",5),("b_zodiac",6)],
    "vote":[("b_ghost",5),("b_black",3),("b_blue",6),("b_erratic",4),("b_magic",6),
            ("b_abandoned",5),("b_anaglyph",4),("b_nebula",5),("b_yellow",6),("b_zodiac",6),("b_green",6),("b_red",6)],
    "economy":[("b_black",3),("b_nebula",5),("b_ghost",5),("b_anaglyph",4),
               ("b_erratic",4),("b_blue",6),("b_zodiac",6),("b_yellow",6),("b_abandoned",5),("b_green",6),("b_red",6)],
    "phases":[("b_nebula",5),("b_erratic",4),("b_blue",6),("b_anaglyph",4),
              ("b_zodiac",6),("b_black",3),("b_abandoned",5),("b_green",6),("b_yellow",6),("b_red",6)]
}


def study(lane):
    from achievement_gate import certified
    from achievement_decks import inventory
    stages=inventory()
    script,folder={"economy":("economic_transfer.py","econ-transfer-1"),"phases":("achievement_phase_policy.py","phase-1"),
                   "vote":("achievement_vote.py","vote-1"),"backbone":("successor_backbone.py","next-backbone-1")}[lane]
    for deck,stake in TASKS[lane]:
        stage=STAGES/deck/f"stake-{stake}"
        if max(stages.get(deck,{}),default=0)+1!=stake or not (stage/"gate.json").exists():continue
        if certified(deck,stake)[0]>=24:continue
        result=stage/folder/"decision.json"
        if result.exists():
            choice=json.loads(result.read_text(encoding="utf8"))
            if not choice["qualified"] or (stage/folder/"gate.json").exists():continue
        yield [script,deck,str(stake)]


def market(start,hours):
    for parts in (16,32):
        while not (LAB/f"games{parts:03}.json").exists():
            if time.monotonic()-start>=hours*3600:return
            time.sleep(20)
        if parts==16:
            deadline=time.monotonic()+150
            while not (LAB/f"student-{parts}/validation.json").exists() and time.monotonic()<deadline:
                time.sleep(5)
        if not (LAB/f"student-{parts}/validation.json").exists():
            yield ["market_student.py","--parts",str(parts)]
        from achievement_decks import inventory
        from achievement_gate import certified
        ordinary=[]
        for back,wins in inventory().items():
            stake=max(wins,default=0)+1
            directory=STAGES/back/f"stake-{stake}"
            if not (directory/"gate.json").is_file() or certified(back,stake)[0]>=24:continue
            base=json.loads((directory/"candidate.json").read_text(encoding="utf8"))
            specialized={"budget","phase_choices","round_policy","tag_weights","market_student","vote_rules","specialist_source","public_guard"}
            if base.get("lowrank") or specialized.intersection(base):continue
            ordinary.append((back,stake))
        for domain,stake in [("purple",6),("gold",8),*sorted(ordinary,key=lambda job:(job[1],job[0]))]:
            if domain=="purple":dest=ROOT/f"runs/ladder-copy60/stake-6-teacher-shop-{parts}"
            elif domain=="gold":dest=ROOT/f"runs/gold-collection/checkered-teacher-shop-{parts}"
            else:dest=STAGES/domain/f"stake-{stake}"/f"teacher-shop-{parts}"
            if not (dest/"decision.json").exists():
                yield ["market_assess.py",domain,"--parts",str(parts)]+([] if domain in ("purple","gold") else ["--stake",str(stake)])


def frontier(start,hours):
    from achievement_decks import inventory
    from achievement_gate import certified
    tried=set()
    while time.monotonic()-start<hours*3600:
        ready=LAB/"student-32/validation.json"
        weight=json.loads(ready.read_text(encoding="utf8"))["policy"] if ready.exists() else None
        for back,wins in inventory().items():
            stake=max(wins,default=0)+1
            stage=STAGES/back/f"stake-{stake}"
            if (back,stake) in tried or not (stage/"gate.json").exists():continue
            base=json.loads((stage/"candidate.json").read_text(encoding="utf8"))
            if base.get("economic_transfer") and base.get("parent_native"):
                script,folder="budget_backbone_fit.py","econ-transfer-backbone"
            elif weight and base.get("market_student") and base["market_student"]["weight"]!=weight:
                script,folder="successor_market_fit.py","adaptive-shop-1"
            else:continue
            tried.add((back,stake))
            study=stage/folder
            if (study/"decision.json").exists():
                decision=json.loads((study/"decision.json").read_text(encoding="utf8"))
                if not decision["qualified"] or (study/"summary.json").exists():continue
            if certified(back,stake)[0]<24:
                yield [script,back,str(stake)]
        time.sleep(45)


def voter_refit():
    from achievement_decks import inventory
    from achievement_gate import certified
    jobs=[]
    stages=inventory()
    for file in STAGES.glob("*/stake-*/vote-1/summary.json"):
        info=json.loads(file.read_text(encoding="utf8"))
        back,stake=info["back"],info["stake"];dest=file.parents[1]/"vote-tuning-1"
        if max(stages.get(back,{}),default=0)+1!=stake or not 20<=info["wins"]<24 or certified(back,stake)[0]>=24:continue
        if (dest/"decision.json").exists():
            decision=json.loads((dest/"decision.json").read_text(encoding="utf8"))
            if not decision["qualified"] or (dest/"summary.json").exists():continue
        jobs.append((info["wins"],back,stake))
    for _,back,stake in sorted(jobs,reverse=True):
        yield ["vote_preference_fit.py",back,str(stake)]


def paired_shop(lane):
    domain=lane.removeprefix("matched-")
    folder=ROOT/("runs/gold-collection/checkered-matched-spend" if domain=="gold" else "runs/ladder-copy60/stake-6-matched-spend")
    if not (folder/"decision.json").exists():
        yield ["paired_shop_value.py",domain]


def main():
    from blue_curriculum import GROUPS,commands
    from blue_priority import permitted
    from achievement_decks import inventory
    parser=argparse.ArgumentParser();parser.add_argument("lane",choices=[*GROUPS,*TASKS,"market","frontier","matched-purple","matched-gold","voter-refit"])
    parser.add_argument("--hours",type=float,default=6.);args=parser.parse_args()
    with (STATE/f"train-{args.lane}.lock").open("a+b") as stream:
        if not stream.seek(0,2):stream.write(b"1");stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return
        start=time.monotonic()
        if args.lane in GROUPS:steps=commands(args.lane,start,args.hours)
        elif args.lane=="market":steps=market(start,args.hours)
        elif args.lane=="frontier":steps=frontier(start,args.hours)
        elif args.lane=="voter-refit":steps=voter_refit()
        elif args.lane.startswith("matched-"):steps=paired_shop(args.lane)
        else:steps=study(args.lane)
        report=STATE/f"train-{args.lane}-status.json"
        def status(command,done):
            record=dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),command=command,finished=done)
            temp=report.with_suffix(".tmp");temp.write_text(json.dumps(record),encoding="utf8");temp.replace(report)
        status(None,False)
        for cmd in steps:
            if time.monotonic()-start>=args.hours*3600:break
            if args.lane not in GROUPS and len(cmd)>1:
                profile=inventory()
                if cmd[1]=="purple" and not permitted(profile,"b_plasma",6):continue
                if cmd[1]=="gold" and not permitted(profile,"b_checkered",8):continue
                if cmd[1].startswith("b_"):
                    n=int(cmd[cmd.index("--stake")+1] if "--stake" in cmd else cmd[2])
                    if not permitted(profile,cmd[1],n):continue
            status(cmd,False);print(datetime.now().isoformat(),cmd,flush=True)
            result=subprocess.run([sys.executable,"-u",*cmd],cwd=ROOT)
            print("Exit",result.returncode,cmd,flush=True)
            if args.lane in GROUPS or args.lane=="voter-refit" or args.lane.startswith("matched-"):result.check_returncode()
            status(None,False)
        status(None,True)


if __name__=="__main__":main()
