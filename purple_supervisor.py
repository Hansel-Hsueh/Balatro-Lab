"""Run the Purple curriculum from one scheduler and retain in-flight workers across restarts."""
from contextlib import contextmanager,ExitStack
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
from purple_campaign import GROUPS,ROOT,STATE,next_job

JOURNAL=STATE/"purple-supervisor-jobs.json"
CONTROL=STATE/"train-purple-supervisor.lock"
k32=ctypes.WinDLL("kernel32",use_last_error=True)
k32.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
k32.OpenProcess.restype=wintypes.HANDLE
k32.GetProcessTimes.argtypes=(wintypes.HANDLE,)+(ctypes.POINTER(wintypes.FILETIME),)*4
k32.CloseHandle.argtypes=(wintypes.HANDLE,)
k32.WaitForSingleObject.argtypes=(wintypes.HANDLE,wintypes.DWORD)


class Memory(ctypes.Structure):
    _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD)]+[(k,ctypes.c_ulonglong) for k in
             ("total","available","page","free_page","virtual","free_virtual","extended")]


def available_gb():
    m=Memory();m.length=ctypes.sizeof(m)
    if not k32.GlobalMemoryStatusEx(ctypes.byref(m)):raise ctypes.WinError(ctypes.get_last_error())
    return m.available/(1024**3)


def birth(pid):
    h=k32.OpenProcess(0x101000,False,pid)
    if not h:return None
    try:
        if k32.WaitForSingleObject(h,0)!=258:return None
        a,b,c,d=(wintypes.FILETIME() for _ in range(4))
        if not k32.GetProcessTimes(h,ctypes.byref(a),ctypes.byref(b),ctypes.byref(c),ctypes.byref(d)):return None
        return int(a.dwLowDateTime)+(int(a.dwHighDateTime)<<32)
    finally:k32.CloseHandle(h)


@contextmanager
def lock(file):
    with file.open("a+b") as stream:
        if not stream.seek(0,2):stream.write(b"1");stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:yield False;return
        try:yield True
        finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def save(path,obj):
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)


def report(lane,cmd,done=False,error=None):
    save(STATE/f"train-{lane}-status.json",dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),
         command=cmd,finished=done,error=error))


def start(lane,cmd):
    log=STATE/"logs"/("train-"+lane+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".log")
    with log.open("xb") as out,Path(str(log)+".err").open("xb") as err:
        env=dict(os.environ,OMP_WAIT_POLICY="PASSIVE",KMP_BLOCKTIME="0")
        if cmd[0]=="plasma_triplet.py":
            # Its full Plasma evaluator installs resampled practice worlds in the training engine.
            engine=str(ROOT/".runtime/copyfast/python")
            env["PYTHONPATH"]=os.pathsep.join(x for x in (engine,env.get("PYTHONPATH","")) if x)
        process=subprocess.Popen([sys.executable,"-B","-u",*cmd],cwd=ROOT,stdin=subprocess.DEVNULL,
             stdout=out,stderr=err,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    stamp=birth(process.pid)
    return process,dict(command=cmd,log=log.relative_to(ROOT).as_posix(),
                        processes=[{"pid":process.pid,"birth":stamp}] if stamp else [])


def run():
    from achievement_decks import inventory
    from blue_priority import active_stake,pending
    from copy_goal_watch import lock_busy
    with lock(CONTROL) as unique,ExitStack() as stack:
        if not unique:return
        db=json.loads(JOURNAL.read_text(encoding="utf8")) if JOURNAL.exists() else {"jobs":{},"turns":{}}
        jobs=db["jobs"];turns=db.setdefault("turns",{});retries=db.setdefault("retries",{})
        holds={};procs={};delay={lane:{} for lane in GROUPS}
        for lane in list(jobs):
            job=jobs[lane]
            if any(birth(x["pid"])==x["birth"] and x["birth"] for x in job["processes"]):
                held=ExitStack()
                if not held.enter_context(lock(STATE/f"train-{lane}.lock")):held.close();continue
                holds[lane]=held;stack.callback(held.close);report(lane,job["command"])
            else:del jobs[lane]
        for lane in GROUPS:
            if lane not in jobs:report(lane,None)
        save(JOURNAL,db)
        watch=[Path(__file__),ROOT/"purple_campaign.py",ROOT/"blue_priority.py"]
        revision=[f.stat().st_mtime_ns for f in watch]
        native_check=0.
        while True:
            if revision!=[f.stat().st_mtime_ns for f in watch]:
                # Release the locks before handing the same process journal to the new scheduler.
                return "reload"
            for lane in list(jobs):
                job=jobs[lane]
                proc=procs.get(lane)
                alive=(proc.poll() is None) if proc else any(
                    x["birth"] and birth(x["pid"])==x["birth"] for x in job["processes"])
                if alive:continue
                err=None
                if proc:err=proc.returncode or None
                elif job.get("log"):
                    logerr=ROOT/(job["log"]+".err")
                    if logerr.exists() and "Traceback (most recent call last)" in logerr.read_text(errors="replace"):err=1
                back=job["command"][1]
                retry=retries.setdefault(lane,{})
                if err:
                    count=retry.get(back,{}).get("count",0)+1
                    seconds=min(1800,90*2**min(count,5))
                    retry[back]=dict(count=count,after=time.time()+seconds)
                    delay[lane][back]=time.monotonic()+seconds
                else:retry.pop(back,None)
                if lane in holds:holds.pop(lane).close()
                procs.pop(lane,None);del jobs[lane];report(lane,None,error=err)
                save(JOURNAL,db)
            p=inventory();missing=pending(p)
            stop=(STATE/"stop-after-current-game").exists()
            if not jobs and (stop or not missing):break
            if missing and not stop and time.monotonic()>=native_check:
                native_check=time.monotonic()+90
                if not lock_busy(STATE/"goal-watch.lock") and not lock_busy(STATE/"finish-queued.lock"):
                    from lab_campaign import spawn
                    spawn("native-watch-purple",["copy_goal_watch.py","--hours","6"])
                    spawn("finish-purple",["copy_goal_watch.py","--finish-queued"])
            free=available_gb()
            limit=4 if free>=3.5 else 2 if free>=2.0 else 1 if free>=1.5 else 0
            if not stop and len(jobs)<limit:
                due={k:{b for b,v in retries.get(k,{}).items() if v["after"]<=time.time()} for k in GROUPS}
                busy_decks={job["command"][1] for job in jobs.values()}
                # Blue follow-up workers own independent locks. Count them too, so an
                # unserved deck gets a turn ahead of a duplicate study on a busy deck.
                for status_file in STATE.glob("train-blue-*-status.json"):
                    lane_name=status_file.name[len("train-"):-len("-status.json")]
                    if not lock_busy(STATE/f"train-{lane_name}.lock"):continue
                    try:
                        entry=json.loads(status_file.read_text(encoding="utf8"))
                    except (FileNotFoundError,json.JSONDecodeError):
                        continue
                    cmd=entry.get("command") or []
                    if len(cmd)>2 and cmd[1] in missing:busy_decks.add(cmd[1])
                ranked=sorted(GROUPS,key=lambda k:(not bool(due[k]),turns.get(k,0)))
                # Fill spare slots with other unfinished decks before doubling up on one.
                passes=[(lane,False) for lane in ranked]+[(lane,True) for lane in ranked]
                for lane,duplicate in passes:
                    if lane in jobs or not missing.intersection(GROUPS[lane]) or lock_busy(STATE/f"train-{lane}.lock"):continue
                    for back,stamp in retries.get(lane,{}).items():
                        if stamp["after"]>time.time():
                            delay[lane][back]=time.monotonic()+stamp["after"]-time.time()
                    blocked=dict(delay[lane])
                    if not duplicate and lane!="purple-confirm":
                        blocked.update({b:float("inf") for b in busy_decks})
                    cmd=None
                    if due[lane]:
                        others={b:float("inf") for b in GROUPS[lane] if b not in due[lane]}
                        cmd=next_job(lane,p,dict(blocked,**others))
                        if cmd is None and duplicate:
                            for b in due[lane]:retries[lane].pop(b,None)
                    if cmd is None:cmd=next_job(lane,p,blocked)
                    if not cmd:continue
                    held=ExitStack()
                    if not held.enter_context(lock(STATE/f"train-{lane}.lock")):held.close();continue
                    try:proc,record=start(lane,cmd)
                    except Exception:held.close();raise
                    holds[lane]=held;stack.callback(held.close);procs[lane]=proc
                    jobs[lane]=record;turns[lane]=time.time();report(lane,cmd);save(JOURNAL,db)
                    print("Started",lane,cmd,flush=True)
                    break
            save(STATE/"purple-supervisor-status.json",dict(pid=os.getpid(),checked=datetime.now().astimezone().isoformat(),
                 active=list(jobs),available_gb=round(free,2),concurrency_limit=limit,priority_stake=active_stake(p),blue_done=15-len(pending(p,5)),purple_done=15-len(pending(p,6))))
            time.sleep(8)
        for lane in GROUPS:report(lane,None,True)


if __name__=="__main__" and run()=="reload":
    subprocess.Popen([sys.executable,"-B","-u",__file__],cwd=ROOT,stdin=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW)
