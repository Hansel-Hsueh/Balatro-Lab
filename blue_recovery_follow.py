"""Continue an unfinished blue-stake learner on new rollouts, retaining the best tested checkpoint."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
if sys.argv[1:2]==["--learn"]:
    sys.path.insert(0,str(Path(__file__).resolve().parent/".runtime/copyfast/python"))
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_recovery import reference,evaluate as base_evaluate
from copy_blue_select import paired
from ladder_store import encode,sha


def generation(st):
    previous=st/"blue-recovery-1";n=1
    if not (previous/"decision.json").exists():return None
    while True:
        following=st/f"blue-recovery-{n+1}"
        if not (following/"decision.json").exists():return n+1
        decision=read(following/"decision.json")
        if decision["qualified"] and not (following/"summary.json").exists():return n+1
        n+=1


def evaluate(p,ss):
    if "blue_trade" in p:
        from blue_lineup_trade import evaluate as trade
        return trade(p,ss)
    return base_evaluate(p,ss)


def copy_checkpoint(source,target):
    if target.is_file():
        assert sig(source)==sig(target)
        return
    tmp=target.with_suffix(f".{os.getpid()}.partial")
    shutil.copyfile(source,tmp);assert sig(source)==sig(tmp);tmp.replace(target)


def learn_more(d):
    import numpy as np
    import torch
    from blue_recovery import collect,pool
    from az_campaign import az
    from achievement_shared import examples
    from ladder_finetune import deploy,learnmodel,pack,update
    plan=read(d/"plan.json");base=read(d/"initial.json")
    snapshots=[int(f.stem[9:]) for f in d.glob("candidate*.json") if f.stem[9:].isdigit()]
    last=max(snapshots);p=read(d/f"candidate{last:02}.json")
    states=pool(d.parent,d,base,plan);net,c,params=learnmodel(p)
    opt=torch.optim.AdamW(params.values(),lr=.00020,weight_decay=.008)
    opt.load_state_dict(torch.load(d/f"optimizer{last:02}.pt",weights_only=True))
    for t in range(last,plan["rounds"]):
        if max(inventory().get(base["back"],{}),default=0)+1!=base["stake"]:return
        m,c=deploy(p);rng=np.random.default_rng(138502+t);jobs=[];seq=0
        fresh=seeds(f"BLUE-RECOVERY-GENERATIONAL-{base['back']}-{base['stake']}",plan["fresh"],t*plan["fresh"])
        for seed in fresh:
            root=az.Game(seed,base["back"],base["stake"],False)
            jobs.extend((seq,seed,1,root.clone()) for _ in range(3));seq+=1
        for section in range(3):
            for win in (0,1):
                group=[x for x in states if x[3:]==(section,win)] or [x for x in states if x[3]==section] or states
                for j in rng.choice(len(group),plan["per_stratum"],replace=len(group)<plan["per_stratum"]):
                    seed,root,ante,_,_=group[int(j)];world=root.clone()
                    world.resample_hidden(f"GEN-BLUE-{base['back']}-{base['stake']}-{t}-{seq}")
                    jobs.extend((seq,seed,ante,world.clone()) for _ in range(3));seq+=1
        rows=[];data=[]
        for offset in range(0,len(jobs),72):
            rr,tr=collect(p,m,c,jobs[offset:offset+72],84109+t*100+offset)
            data+=examples([dict(r,seed=str(r["group"])) for r in rr],tr);rows+=rr
        del m
        stat=update(net,params,opt,data,73424+t,6000)
        p=dict(base,lowrank=pack(params),recovery_round=t+1)
        write(d/f"games{t+1:02}.json",rows);write(d/f"fit{t+1:02}.json",stat)
        torch.save(opt.state_dict(),d/f"optimizer{t+1:02}.pt");write(d/f"candidate{t+1:02}.json",p)
        print("Continued blue curriculum",p["back"],p["stake"],t+1,len(rows),flush=True)


def train(back,stake,index):
    progress=inventory()
    if stake>5 or max(progress.get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);old=st/f"blue-recovery-{index-1}";d=st/f"blue-recovery-{index}"
    assert index>=2 and (old/"decision.json").exists()
    previous=read(old/"plan.json");old_decision=read(old/"decision.json")
    old_end=previous["rounds"];end=old_end+24
    d.mkdir(exist_ok=True);pf=d/"plan.json"
    if not pf.exists():
        best=old_decision["best"];assert int(best) in previous["checks"]
        ref=reference(st)
        # Never discard an independently superior developmental incumbent just because its single official sample missed 24.
        if old_decision.get("qualified") and (old/"candidate.json").exists():
            ref=old/"candidate.json"
        tapes=dict(previous["tapes"])
        for file in sorted(st.glob("blue-*/train-1.json")):
            rows=read(file)
            if isinstance(rows,list) and rows and all("tape" in row and row.get("back")==back and row.get("stake")==stake for row in rows):
                tapes[file.relative_to(ROOT).as_posix()]=sig(file)
        init=read(old/"initial.json");cp=old/f"candidate{int(best):02}.json";opt=old/f"optimizer{int(best):02}.pt"
        plan=dict(source=sig(ROOT/"blue_recovery.py"),continuation=sig(__file__),generation=index,reference=ref.relative_to(ROOT).as_posix(),
                  reference_hash=sig(ref),initial=sha(encode(init)),tapes=tapes,fresh=18,per_stratum=5,
                  start_model=cp.relative_to(ROOT).as_posix(),start_hash=sig(cp),start_optimizer=opt.relative_to(ROOT).as_posix(),
                  optimizer_hash=sig(opt),rounds=end,checks=[old_end+12,end],panels=[80,96])
        write(d/"initial.json",init);write(pf,plan)
    plan=read(pf);ref=ROOT/plan["reference"]
    assert plan["source"]==sig(ROOT/"blue_recovery.py") and plan["continuation"]==sig(__file__) and sig(ref)==plan["reference_hash"]
    cp,opt=ROOT/plan["start_model"],ROOT/plan["start_optimizer"]
    assert sig(cp)==plan["start_hash"] and sig(opt)==plan["optimizer_hash"]
    copy_checkpoint(opt,d/f"optimizer{old_end:02}.pt")
    copy_checkpoint(cp,d/f"candidate{old_end:02}.json")
    if not (d/f"candidate{end:02}.json").exists():
        subprocess.run([sys.executable,"-B","-u",__file__,"--learn",str(d)],cwd=ROOT,check=True)
    if max(inventory().get(back,{}),default=0)+1!=stake:return
    used=set()
    for j in range(1,index+1):
        folder=st/f"blue-recovery-{j}"
        used.update(read(folder/"positions.json")["training_seeds"])
        for file in folder.glob("games[0-9]*.json"):
            used.update(r["seed"] for r in read(file))
        if j<index:
            for file in [*folder.glob("held-*.json"),*folder.glob("baseline-*.json")]:used.update(r["seed"] for r in read(file))
    if (d/"prior-seeds.json").exists():assert set(read(d/"prior-seeds.json"))==used
    else:write(d/"prior-seeds.json",sorted(used))
    held={};confirm=None
    for label,n in zip(("A","B"),plan["panels"]):
        ss=seeds(f"BLUE-RECOVERY-G{index}-{back}-{stake}-{label}",n);assert not used&set(ss);used.update(ss)
        basefile=d/f"baseline-{label}.json"
        if not basefile.exists():write(basefile,evaluate(read(ref),ss))
        held[label]={}
        for k in plan["checks"] if label=="A" else [best]:
            fp=d/f"held-{label}-{k}.json";p=read(d/f"candidate{k:02}.json")
            assert p["lowrank"]!=read(cp)["lowrank"]
            if not fp.exists():write(fp,evaluate(p,ss))
            held[label][k]=paired(read(fp),read(basefile))
        write(d/"development.json",held)
        if label=="A":best=max(held[label],key=lambda x:held[label][x]["wins"])
        else:confirm=held[label][best]
    a=held["A"][best];passed=bool(a["improved"]>a["lost"] and confirm["improved"]>confirm["lost"])
    decision=dict(best=best,first=held["A"],confirm=confirm,qualified=passed)
    write(d/"decision.json",decision)
    print("New 24-round learner",back,stake,index,held,flush=True)
    if passed and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    if sys.argv[1]=="--learn":learn_more(Path(sys.argv[2]))
    else:train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
