"""Run checkpointed training until the detached profile records every Purple Stake win."""
from datetime import datetime
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".runtime/copy60"
GROUPS = {
    "blue-weight-transfer": ("b_anaglyph","b_black","b_painted","b_nebula","b_erratic"),
    "purple-confirm": tuple("b_abandoned b_painted b_yellow b_anaglyph b_erratic b_nebula b_black b_blue b_zodiac b_magic b_ghost b_green b_red".split()),
    "purple-relay-1": ("b_yellow", "b_green", "b_nebula", "b_black", "b_anaglyph"),
    "purple-relay-2": ("b_zodiac", "b_red", "b_abandoned", "b_painted", "b_checkered"),
    "purple-relay-3": ("b_blue", "b_magic", "b_ghost", "b_erratic"),
    "purple-recovery": ("b_green","b_ghost","b_magic","b_red","b_zodiac","b_yellow","b_blue","b_black","b_nebula","b_abandoned","b_painted","b_anaglyph","b_erratic"),
    "purple-swap": tuple("b_yellow b_painted b_abandoned b_plasma b_blue b_black b_green b_ghost b_nebula b_red b_zodiac b_magic b_erratic b_anaglyph".split()),
    "purple-search": tuple("b_yellow b_blue b_abandoned b_plasma b_green b_zodiac b_black b_magic b_ghost b_red b_painted b_anaglyph b_nebula b_erratic".split()),
    "purple-farm": tuple("b_yellow b_plasma b_blue b_black b_abandoned b_green b_magic b_zodiac b_ghost b_red b_painted b_nebula b_erratic b_anaglyph".split()),
    "purple-combine": tuple("b_green b_red b_yellow b_blue b_abandoned b_zodiac b_ghost b_magic b_nebula b_erratic b_anaglyph b_painted b_black".split()),
    "purple-committee": tuple("b_yellow b_blue b_ghost b_abandoned b_zodiac b_green b_red b_magic b_black b_painted b_nebula b_erratic b_anaglyph".split()),
    "purple-voter": tuple("b_yellow b_blue b_zodiac b_green b_red b_magic b_ghost b_nebula b_black b_abandoned b_anaglyph b_painted b_erratic".split()),
    "purple-first-tag": ("b_yellow","b_ghost","b_zodiac","b_blue","b_red","b_green","b_magic","b_black","b_painted","b_anaglyph","b_abandoned","b_nebula","b_erratic"),
    "purple-planets": ("b_yellow","b_blue","b_zodiac","b_ghost","b_magic","b_green","b_red","b_black","b_nebula","b_abandoned","b_painted","b_anaglyph","b_erratic"),
    "purple-selection": ("b_yellow","b_blue","b_red","b_green","b_zodiac","b_magic","b_ghost","b_black","b_painted","b_anaglyph","b_abandoned","b_nebula","b_erratic"),
    "purple-triplet": ("b_plasma",),
    "purple-growth": ("b_plasma",),
    "purple-plasma": ("b_plasma",),
}


def next_job(lane, profile, deferred):
    from achievement_decks import stage_path
    from achievement_gate import certified
    from az_campaign import read
    from blue_priority import pending
    jobs = []
    for order, back in enumerate(GROUPS[lane]):
        if back not in pending(profile) or time.monotonic() < deferred.get(back, 0):
            continue
        stake = max(profile.get(back, {}), default=0) + 1
        if lane=="blue-weight-transfer":
            if stake>5:continue
            from blue_weight_transfer import next_generation
            st=stage_path(back,stake)
            if not (st/"gate.json").exists() or certified(back,stake)[0]>=24:continue
            g=next_generation(st)
            if g:jobs.append((g,order,["blue_weight_transfer.py",back,str(stake),str(g)]))
            continue
        if lane in ("purple-farm","purple-search","purple-swap"):
            if back=="b_plasma":
                d=ROOT/"runs/ladder-copy60"/f"stake-6-{lane}-001"
                from copy_curriculum import registry
                ls=registry()[0]
                if (ls.stage(6)/"gate-result.json").exists() and ls.gate_count(6)>=24:continue
            else:
                st=stage_path(back,stake)
                if not (st/"gate.json").exists() or certified(back,stake)[0]>=24:continue
                d=st/(lane+"-1")
            decision=d/"decision.json"
            if decision.exists() and (back=="b_plasma" or not read(decision)["qualified"] or (d/"summary.json").exists()):continue
            return [{"purple-farm":"purple_farm.py","purple-search":"purple_public_policy.py","purple-swap":"purple_swap_policy.py"}[lane],back,str(stake)]
        if lane=="purple-combine":
            from purple_combine import source_options
            st=stage_path(back,stake);d=st/"purple-combine-1"
            if not (st/"gate.json").is_file() or certified(back,stake)[0]>=24:continue
            if (d/"decision.json").exists() and (not read(d/"decision.json")["qualified"] or (d/"summary.json").exists()):continue
            if (d/"plan.json").exists() or source_options(st):return ["purple_combine.py",back,str(stake)]
            continue
        if lane=="purple-confirm":
            from purple_confirmation import eligible
            st=stage_path(back,stake)
            if (st/"gate.json").is_file() and certified(back,stake)[0]<24:
                src=eligible(st)
                if src:return ["purple_confirmation.py",back,str(stake),src.name]
                from purple_absolute import evidence
                alternate=evidence(st)
                if alternate:return ["purple_absolute.py",back,str(stake),alternate.relative_to(st).as_posix()]
            continue
        if lane in ("purple-selection","purple-planets","purple-first-tag"):
            # Selection is hard-coded to stake 6. The tag and planet trainers accept the actual stake.
            if lane=="purple-selection" and stake!=6:
                continue
            st=stage_path(back,stake)
            if not (st/"gate.json").is_file() or certified(back,stake)[0]>=24:
                continue
            d=st/(lane+"-1")
            if (d/"decision.json").is_file() and (not read(d/"decision.json")["qualified"] or (d/"summary.json").is_file()):
                continue
            return ["purple_selection.py",back] if lane=="purple-selection" else [lane.replace("-","_")+".py",back,str(stake)]
        if back == "b_plasma":
            from copy_curriculum import registry
            store = registry()[0]
            if (store.stage(6) / "gate-result.json").exists() and store.gate_count(6) >= 24:
                continue
            base = ROOT / "runs/ladder-copy60"
            if lane=="purple-growth":
                if not (base/"stake-6-purple-growth-001/decision.json").exists():
                    return ["plasma_growth_study.py",back]
                continue
            if lane=="purple-triplet":script,prefix="plasma_triplet.py","stake-6-purple-triplet-"
            else:script, prefix = "purple_plasma.py", "stake-6-purple-lineup-"
        else:
            base = stage_path(back, stake)
            if not (base / "gate.json").is_file() or certified(back, stake)[0] >= 24:
                continue
            if lane=="purple-committee":
                # Committee fitting and native evaluation both use the candidate's actual stake.
                script,prefix="purple_committee.py","purple-committee-"
            elif lane=="purple-voter":
                from purple_voter import reference as voter_reference
                if voter_reference(base) is None:continue
                script,prefix="purple_voter.py","purple-voter-"
            elif lane=="purple-recovery":
                if stake!=6:
                    continue
                script, prefix = "purple_recovery.py", "purple-recovery-"
            else:
                script, prefix = "purple_relay.py", "purple-relay-"
        generation = 1
        while True:
            folder = base / f"{prefix}{generation:03}"
            decision = folder / "decision.json"
            if not decision.exists():
                break
            if read(decision)["qualified"]:
                if back == "b_plasma":
                    if not (folder/"official/summary.json").exists():
                        generation = None
                        break
                elif not (folder/"summary.json").exists():
                    break
            generation += 1
        if generation is not None:
            if script=="purple_relay.py":
                pf=base/f"purple-relay-{generation:03}"/"plan.json"
                if not pf.exists() or read(pf).get("league"):
                    script="purple_league.py"
            jobs.append((generation, order, [script, back, str(stake), str(generation)]))
    return min(jobs)[-1] if jobs else None


def worker(lane):
    from achievement_decks import inventory
    from blue_priority import pending
    from az_campaign import write
    failures, deferred = {}, {}
    def status(cmd=None, finished=False, error=None):
        path = STATE / f"train-{lane}-status.json"
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        write(temp, dict(pid=os.getpid(), checked=datetime.now().astimezone().isoformat(),
                         command=cmd, finished=finished, error=error))
        temp.replace(path)
    with (STATE/f"train-{lane}.lock").open("a+b") as lock:
        if not lock.seek(0, 2):
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return
        status()
        while not (STATE / "stop-after-current-game").exists():
            profile = inventory()
            if not pending(profile).intersection(GROUPS[lane]):
                break
            cmd = next_job(lane, profile, deferred)
            if cmd is None:
                status()
                time.sleep(35)
                continue
            status(cmd)
            print(datetime.now().isoformat(), cmd, flush=True)
            result = subprocess.run([sys.executable, "-B", "-u", *cmd], cwd=ROOT)
            back = cmd[1]
            if result.returncode:
                failures[back] = failures.get(back, 0) + 1
                deferred[back] = time.monotonic() + min(1800, 60 * 2 ** min(failures[back], 5))
                status(cmd, error=result.returncode)
            else:
                failures.pop(back, None)
        status(finished=True)


if __name__ == "__main__":
    worker(sys.argv[1])
