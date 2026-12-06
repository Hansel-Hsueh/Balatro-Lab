"""Continue Purple policy-gradient training from full games and reachable earlier positions."""
from pathlib import Path
import subprocess
import sys
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from az_campaign import ROOT,read,seeds,sig,write
from blue_benchmark import behavior,runner
from blue_recovery import initializer,reference
from blue_recovery_follow import copy_checkpoint
from copy_blue_select import paired
from ladder_store import encode,sha


def train(back,stake,g):
    if stake!=6 or max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:
        return
    st=stage_path(back,stake)
    d=st/f"purple-recovery-{g:03}"
    d.mkdir(exist_ok=True)
    ref=reference(st)
    _,base=check_gate(back,stake)
    if not (d/"plan.json").exists():
        plans=sorted(st.glob("teacher-shop-*/train-1.json"))
        tapes=plans[:1]
        if not tapes:
            bank=d/"train-openings.json"
            if not bank.is_file():
                write(bank,runner(read(ref),seeds(f"PURPLE-RECOVERY-BANK-{back}",80)))
            tapes=[bank]
        plan=dict(source=sig(ROOT/"blue_recovery.py"),trainer=sig(__file__),reference=ref.relative_to(ROOT).as_posix(),
                  reference_hash=sig(ref),tapes={f.relative_to(ROOT).as_posix():sig(f) for f in tapes},
                  fresh=12,per_stratum=6,rounds=24*g,checks=[24*g-12,24*g],panels=[64,80])
        if g==1:
            init=initializer(base,read(ref))
        else:
            old=st/f"purple-recovery-{g-1:03}"
            last=read(old/"decision.json")["best"]
            init=read(old/"initial.json")
            source=old/f"candidate{last:02}.json"
            optim=old/f"optimizer{last:02}.pt"
            plan.update(start_model=source.relative_to(ROOT).as_posix(),start_hash=sig(source),
                        start_optimizer=optim.relative_to(ROOT).as_posix(),optimizer_hash=sig(optim))
        write(d/"initial.json",init)
        plan["initial"]=sha(encode(init))
        write(d/"plan.json",plan)
    plan=read(d/"plan.json")
    assert plan["trainer"]==sig(__file__) and plan["source"]==sig(ROOT/"blue_recovery.py")
    ref=ROOT/plan["reference"]
    assert sig(ref)==plan["reference_hash"]
    if g>1:
        source=ROOT/plan["start_model"]
        opt=ROOT/plan["start_optimizer"]
        assert sig(source)==plan["start_hash"] and sig(opt)==plan["optimizer_hash"]
        copy_checkpoint(source,d/f"candidate{24*(g-1):02}.json")
        copy_checkpoint(opt,d/f"optimizer{24*(g-1):02}.pt")
    if not (d/f"candidate{plan['rounds']:02}.json").is_file():
        worker="blue_recovery.py" if g==1 else "blue_recovery_follow.py"
        subprocess.run([sys.executable,"-B","-u",worker,"--learn",str(d)],cwd=ROOT,check=True)
    if max(inventory()[back],default=0)+1!=stake or certified(back,stake)[0]>=24:
        return
    used=set()
    for j in range(1,g+1):
        folder=st/f"purple-recovery-{j:03}"
        used.update(read(folder/"positions.json")["training_seeds"])
        for f in folder.glob("games[0-9]*.json"):
            used.update(r["seed"] for r in read(f))
        if j<g:
            for f in folder.glob("held-*.json"):
                used.update(r["seed"] for r in read(f))
    result={};best=None
    for label,count in zip(("A","B"),plan["panels"]):
        panel=seeds(f"PURPLE-RECOVERY-{back}-{g}-{label}",count)
        assert not set(panel)&used
        used.update(panel)
        baseline=d/f"baseline-{label}.json"
        if not baseline.exists():
            write(baseline,runner(read(ref),panel))
        result[label]={}
        for k in plan["checks"] if best is None else (best,):
            f=d/f"held-{label}-{k}.json"
            if not f.exists():
                write(f,runner(read(d/f"candidate{k:02}.json"),panel))
            result[label][k]=paired(read(f),read(baseline))
        write(d/"development.json",result)
        if best is None:
            best=max(plan["checks"],key=lambda k:result["A"][k]["wins"])
        print(back,g,label,result[label],flush=True)
    write(d/"prior-seeds.json",sorted(used))
    a,b=(result[label][best] for label in ("A","B"))
    good=all(r["improved"]>r["lost"] for r in (a,b))
    winner=read(d/f"candidate{best:02}.json")
    known=[read(q.parent/"candidate.json") for q in st.rglob("protocol.json") if q.parent!=d and (q.parent/"candidate.json").is_file()]
    good=good and all(behavior(old)!=behavior(winner) for old in known)
    write(d/"decision.json",dict(best=best,first=result["A"],confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,runner)


if __name__=="__main__":
    train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
