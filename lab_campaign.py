"""Start the existing checkpointed campaign from this installation."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".runtime/copy60"
LANES = ("economy", "phases", "market", "vote", "frontier", "backbone", "matched-purple", "matched-gold", "voter-refit")


def spawn(name, args):
    log = STATE / "logs" / (name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".log")
    with log.open("xb") as out, Path(str(log) + ".err").open("xb") as err:
        proc = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    return {"pid": proc.pid, "log": log.relative_to(ROOT).as_posix()}


def ensure_blue_workers():
    from achievement_decks import inventory
    from blue_curriculum import GROUPS,work
    from copy_goal_watch import lock_busy
    if (STATE/"stop-after-current-game").exists():return
    profile=inventory();manifest=STATE/"active-campaign.json"
    campaign=json.loads(manifest.read_text(encoding="utf8"));changed=False
    for lane in GROUPS:
        if lock_busy(STATE/f"train-{lane}.lock"):continue
        job,waiting=work(lane,profile)
        if job or (lane.startswith("blue-follow-") and waiting):
            entry=spawn("train-"+lane,["achievement_continuation.py",lane,"--hours","10"])
            campaign["training"][lane]=dict(entry,status=f".runtime/copy60/train-{lane}-status.json")
            changed=True
    if changed:
        tmp=manifest.with_suffix(".blueworkers.tmp")
        tmp.write_text(json.dumps(campaign,ensure_ascii=False,indent=2),encoding="utf8");tmp.replace(manifest)


def ensure_purple_workers():
    from achievement_decks import inventory
    from blue_priority import pending
    from copy_goal_watch import lock_busy
    from purple_supervisor import CONTROL
    if ((STATE/"stop-after-current-game").exists() or (STATE/"purple-coordinator-handover").exists()
            or lock_busy(CONTROL) or not pending(inventory())):
        return
    spawn("purple-supervisor", ["purple_supervisor.py"])


def resume():
    from copy_goal_watch import lock_busy
    from copy_session import executable_of
    manifest = STATE / "active-campaign.json"
    campaign = json.loads(manifest.read_text(encoding="utf8"))
    if (STATE / "stop-after-current-game").exists():
        (STATE / "stop-after-current-game").unlink()
    if not lock_busy(STATE / "goal-watch.lock"):
        job = spawn("native-watch", ["copy_goal_watch.py", "--hours", "6"])
        campaign["native"].update(job, status=".runtime/copy60/goal-watch-status.json")
    from achievement_decks import inventory
    from blue_priority import pending
    from blue_curriculum import GROUPS
    progress=inventory();blue=pending(progress)
    campaign["priority"]="all_15_exact_blue_stake_wins" if pending(progress,5) else ("all_15_exact_purple_stake_wins" if blue else "remaining_steam_achievements")
    if blue:ensure_purple_workers()
    lanes=(*GROUPS,"frontier") if blue else LANES
    for lane in lanes:
        if lane in GROUPS:
            from blue_curriculum import work
            job,waiting=work(lane,inventory())
            if not job and not (lane.startswith("blue-follow-") and waiting):continue
        if lane.startswith("matched-"):
            domain=lane.removeprefix("matched-")
            folder=ROOT/("runs/gold-collection/checkered-matched-spend" if domain=="gold" else "runs/ladder-copy60/stake-6-matched-spend")
            if (folder/"decision.json").exists():
                continue
        if lock_busy(STATE / f"train-{lane}.lock"):
            continue
        record = spawn("train-" + lane, ["achievement_continuation.py", lane, "--hours", "6"])
        campaign["training"][lane] = dict(record, status=f".runtime/copy60/train-{lane}-status.json")
    gold = campaign["specialist_training"]["gold_phases"]
    if not blue and not (ROOT / gold["result"]).is_file():
        pid = gold.get("pid")
        exe = executable_of(pid) if pid else None
        if exe is None or not exe.is_relative_to(ROOT):
            gold.update(spawn("gold-phases", ["gold_phase_route.py"]))
    if not lock_busy(STATE / "finish-queued.lock"):
        for _ in range(30):
            if lock_busy(STATE / "goal-watch.lock"):
                break
            time.sleep(.25)
        record = spawn("finish-queued", ["copy_goal_watch.py", "--finish-queued"])
        campaign["native"]["finish_queued"] = dict(record, status=".runtime/copy60/finish-queued-status.json")
    campaign["project_root"] = str(ROOT)
    campaign["checked"] = datetime.now().astimezone().isoformat()
    temp = manifest.with_suffix(".resume.tmp")
    temp.write_text(json.dumps(campaign, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(manifest)


if __name__ == "__main__":
    resume()
