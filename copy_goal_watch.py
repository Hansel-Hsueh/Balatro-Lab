"""Run one certified native milestone or one newly available stake evaluation at a time."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
STATE=ROOT/".runtime/copy60"


def refresh_records():
    from achievement_decks import LAB
    from az_campaign import read
    report=ROOT/"ACHIEVEMENTS.md"
    receipts=[*LAB.glob("*/*/summary.json"),*LAB.glob("*/*/*/summary.json"),
              *(ROOT/"runs/gold-collection").glob("*/official/summary.json"),LAB/"current-audit.json"]
    from achievement_progress import comparison_studies
    receipts.extend(folder/"development.json" for _,folder in comparison_studies())
    if not report.exists() or any(f.is_file() and f.stat().st_mtime>report.stat().st_mtime for f in receipts):
        subprocess.run([sys.executable,"achievement_progress.py"],check=True)
    manifest=STATE/"active-campaign.json";audit=LAB/"current-audit.json"
    if manifest.exists() and audit.exists():
        m=read(manifest);a=read(audit)
        from achievement_decks import inventory
        from blue_priority import pending
        profile=inventory()
        priority="all_15_exact_blue_stake_wins" if pending(profile,5) else ("all_15_exact_purple_stake_wins" if pending(profile,6) else "remaining_steam_achievements")
        if m.get("last_verified_at")!=a["timestamp"] or m.get("priority")!=priority:
            m.update(last_verified_at=a["timestamp"],verified_wins=a["new_verified_wins"],steam=a["steam_unlocked"],
                     gold_decks=a["gold_decks"],gold_stickers=a["gold_stickers"],steam_query=a["steam_query"],priority=priority)
            tmp=manifest.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(m,indent=2,ensure_ascii=False),encoding="utf8");tmp.replace(manifest)


def schedule_preparation():
    status=STATE/"train-stage-preparation-status.json"
    if lock_busy(STATE/"train-stage-preparation.lock"):return
    if status.exists():
        from az_campaign import read
        last=read(status)
        if last.get("error") and time.time()-status.stat().st_mtime<120:return
    from lab_campaign import spawn
    spawn("stage-preparation",["copy_goal_watch.py","--prepare"])


def prepare():
    from achievement_train_queue import next_target
    from az_campaign import write
    from purple_supervisor import lock
    status=STATE/"train-stage-preparation-status.json"
    with lock(STATE/"train-stage-preparation.lock") as owned:
        if not owned:return 0
        while not (STATE/"stop-after-current-game").exists():
            job=next_target()
            if not job:break
            n,back=job;cmd=["achievement_train_queue.py","--stage",back,str(n)]
            write(status,dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),command=cmd,finished=False))
            result=subprocess.run([sys.executable,"-B","-u",*cmd],cwd=ROOT)
            if result.returncode:
                write(status,dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),
                                  command=cmd,finished=True,error=result.returncode))
                return result.returncode
            from lab_campaign import ensure_blue_workers
            ensure_blue_workers()
            subprocess.run([sys.executable,"-B","achievement_progress.py"],check=True,cwd=ROOT)
        write(status,dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),command=None,finished=True))
    return 0


def tick():
    if lock_busy(STATE/"manual-session.lock"):return 3
    if (STATE/"stop-after-current-game").exists():return 3
    from achievement_campaign import next_qualified
    from achievement_train_queue import next_target
    from achievement_decks import BACKS,stage_path
    from copy_session import live,pidfile
    from az_campaign import read
    refresh_records()
    from lab_campaign import ensure_purple_workers
    ensure_purple_workers()
    from achievement_decks import inventory
    from blue_priority import pending
    blue_due=STATE/"blue-workers-last-check.json"
    if (not blue_due.exists() or time.time()-blue_due.stat().st_mtime>180) and pending(inventory(),5):
        from blue_curriculum import GROUPS
        from lab_campaign import ensure_blue_workers
        needs=pending(inventory(),5)
        if any(needs.intersection(GROUPS[k]) and not lock_busy(STATE/f"train-{k}.lock") for k in ("blue-follow-1","blue-follow-2")):
            ensure_blue_workers()
        from az_campaign import write
        write(blue_due,dict(checked=datetime.now().astimezone().isoformat()))
    if live():
        pid=read(pidfile())
        target=(pid["back"],pid["stake"])
    else:
        target=next_qualified()
    if target:
        back,stake=target
        from achievement_decks import inventory
        repeat=back in BACKS and stake==8 and bool(inventory().get(back,{}).get(8))
        if repeat and not live() and next_target():
            schedule_preparation()
        command=[sys.executable,"-u","copy_stage_run.py",str(stake),"--back",back]
        if repeat:
            command.append("--repeat-gold")
        print("Native game",back,stake,flush=True)
        subprocess.run(command,check=True)
        subprocess.run([sys.executable,"achievement_audit.py"],check=True)
        subprocess.run([sys.executable,"achievement_progress.py"],check=True)
        from blue_priority import DECKS,pending
        profile=inventory()
        for n,name in ((5,"blue"),(6,"purple")):
            milestone=STATE/f"all-{name}-verified.json"
            if not pending(profile,n) and not milestone.exists():
                from az_campaign import write
                write(milestone,{"checked":datetime.now().astimezone().isoformat(),"slot":1,
                                 f"exact_{name}_wins":{b:profile[b][n] for b in DECKS}})
                if n==6 and not (STATE/"stop-after-current-game").exists():
                    subprocess.run([sys.executable,"lab_campaign.py"],check=True)
        return 0
    if next_target():
        schedule_preparation()
    from achievement_decks import inventory
    from blue_priority import permitted,pending
    progress=inventory()
    for back,wins in progress.items():
        stake=max(wins,default=0)+1
        if back not in BACKS or stake>8 or not permitted(progress,back,stake):continue
        trial=stage_path(back,stake)/"budget-1"
        if (trial/"decision.json").is_file() and not (trial/"gate.json").is_file():
            if read(trial/"decision.json")["qualified"]:
                print("Frozen economic policy qualification",back,stake,flush=True)
                subprocess.run([sys.executable,"-u","achievement_budget_gate.py",back,str(stake)],check=True)
                subprocess.run([sys.executable,"achievement_progress.py"],check=True)
                return 0
    from specialist_exam import next_study
    if pending(progress,5):return 3  # Plasma Purple / Checkered Gold specialists wait for all Blue clears.
    specialist=next_study(allow_gold=not pending(progress))
    if specialist:
        domain,study=specialist
        subprocess.run([sys.executable,"-u","specialist_exam.py",domain,str(study)],check=True)
        subprocess.run([sys.executable,"achievement_progress.py"],check=True)
        return 0
    return 3


def watch(hours):
    import msvcrt
    lock=STATE/"goal-watch.lock"
    with lock.open("a+b") as stream:
        if not stream.seek(0,2):stream.write(b"1");stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print("A native campaign watcher is already active",flush=True)
            return 0
        start=time.monotonic();failures=0
        status=STATE/"goal-watch-status.json"
        while time.monotonic()-start<hours*3600:
            audit=ROOT/"runs/achievement-decks/current-audit.json"
            if audit.exists():
                v=json.loads(audit.read_text(encoding="utf8"))
                if v["steam_unlocked"]==v["steam_total"]==31 and v["gold_decks"]==15 and v["gold_stickers"]==150:
                    return 0
            status.write_text(json.dumps(dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),
                                    native_win_limit="all current first clears",duration_hours=hours)),encoding="utf8")
            result=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--tick"])
            if result.returncode==0:
                failures=0
                continue
            if result.returncode==3:
                failures=0
                time.sleep(25)
                continue
            failures+=1
            if failures>=3:return result.returncode
            time.sleep(5)
        return 0


def lock_busy(file):
    import msvcrt
    if not file.exists():return False
    with file.open("r+b") as stream:
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return True
        stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        return False


def finish_queued():
    """Take over at the end of the initial watch until queued training and its real games finish."""
    import msvcrt
    from contextlib import ExitStack
    with (STATE/"finish-queued.lock").open("a+b") as stream, ExitStack() as owned:
        if not stream.seek(0,2):stream.write(b"1");stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return 0
        status=STATE/"finish-queued-status.json";stop=STATE/"stop-after-current-game"
        failures=0;handed_off=False
        while not stop.exists():
            if not handed_off:
                guard=(STATE/"goal-watch.lock").open("r+b")
                try:msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:guard.close()
                else:
                    owned.enter_context(guard);handed_off=True
            external=not handed_off
            lanes=[f.stem for f in STATE.glob("train-*.lock") if lock_busy(f)]
            state=dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),initial_watch=external,training=lanes)
            status.write_text(json.dumps(state),encoding="utf8")
            if external:
                time.sleep(45);continue
            audit=ROOT/"runs/achievement-decks/current-audit.json"
            if audit.exists():
                a=json.loads(audit.read_text(encoding="utf8"))
                if a["steam_unlocked"]==a["steam_total"]==31 and a["gold_decks"]==15 and a["gold_stickers"]==150:break
            result=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--tick"])
            if result.returncode==0:
                failures=0;continue
            if result.returncode==3:
                failures=0
                if not lanes:
                    from achievement_decks import inventory
                    from blue_priority import pending
                    if not pending(inventory()):break
                time.sleep(25);continue
            failures+=1
            if failures>=3:return result.returncode
            time.sleep(10)
        status.write_text(json.dumps(dict(pid=os.getpid(),finished=True,checked=datetime.now().astimezone().isoformat())),encoding="utf8")
        return 0


if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("--tick",action="store_true")
    args.add_argument("--finish-queued",action="store_true");args.add_argument("--prepare",action="store_true")
    args.add_argument("--hours",type=float,default=6.);a=args.parse_args()
    sys.exit(prepare() if a.prepare else finish_queued() if a.finish_queued else tick() if a.tick else watch(a.hours))
