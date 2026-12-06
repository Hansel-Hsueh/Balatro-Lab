"""Test a learned cross-engine shop adviser through the incumbent's normal decisions."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["purple"]:
    sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,episodes,proof,stage_path
from az_campaign import Actor,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from copy_session import OUT
from gold_refine import FixedRoute
from gold_route import games as gold_games
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from market_student import Advisor,LAB
from native_visible import J


def validate(p):
    info=p["market_student"]
    assert info["adviser_code"]==sig(ROOT/"market_student.py") and info["runner"]==sig(__file__)
    assert info["weight"]==sig(ROOT/info["file"])
    assert read((ROOT/info["file"]).parent/"validation.json")["policy"]==info["weight"]


def set_advisor(p):
    validate(p)
    return Advisor(ROOT/p["market_student"]["file"],p["market_student"]["rule"])


def plasma_games(p,ss,quick=False):
    from copy_portfolio import PortfolioActor
    from copy_rescue import Rescue
    from ladder_checked import run
    from ladder_e import Delta
    parent=PortfolioActor if quick else Rescue
    adviser=set_advisor(p)
    class ShopActor(parent):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            adviser.apply(e,active,op,cm,ds,"b_plasma",p["stake"])
            return op,cm,ds,extra
    model,cfg=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=cfg
    rows,_=run(model,cfg,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,
               0 if quick else p["look"],True,stake=p["stake"],actor_cls=ShopActor,actor_kw=kw,skip=True)
    return rows,dict(checked=adviser.checked,changed=adviser.changed)


def regular_games(p,ss,quick=False,after_guard=None):
    gold=bool(p.get("gold_route"));back=p["back"];stake=p["stake"];n=len(ss)
    model,cfg=deploy(p)
    if gold:model=FixedRoute(model,[p["gold_route"]],set(p["missing_at_fit"]))
    actor=Actor(p["w"],model,False,np.random.default_rng(8))
    adviser=set_advisor(p) if after_guard is None else after_guard
    env=make_env(cfg,num_envs=n,seed=30271,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=5,
                 snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=gold)
    env.set_seeds(list(range(n)),ss)
    rows=[None]*n;tapes=[[] for _ in ss];active=np.ones(n,bool)
    for _ in range(1500):
        if not active.any():break
        op,cm,ds,_=actor.act(env,active)
        if after_guard is None:adviser.apply(env,active,op,cm,ds,back,stake)
        if gold:
            arr=np.asarray(env.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6 if quick else p["guard"],1))
            op,cm,ds=arr[:,0].astype(np.int32),arr[:,1].astype(np.uint32),arr[:,2].astype(np.int32)
        if after_guard is not None:adviser.apply(env,active,op,cm,ds,back,stake)
        special={}
        for i in np.flatnonzero(active):
            ac=actioncode(env.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(ac)
            if env.glob_f[i,0]==1 and env.glob_f[i,29]>.5 and env.glob_i[i,0]==1:
                special[i]=(env.game(int(i)),ac)
        _,done,tr=env.step(op,cm,ds);assert not np.any(tr & active)
        ends={r[0]:r for r in env.pop_episodes()};audit=env.audit_last()
        for i in np.flatnonzero(active & done):
            pr=proof(audit[i],special.get(i));win=verdict(pr);r=ends[i]
            assert r[1]==ss[i] and r[2:4]==(back,stake) and r[5]==bool(win) and not r[9] and not r[10]
            owned=[]
            if gold and win:
                g,ac=special[i];g.step(ac);assert g.is_terminal() and g.run_won
                owned=[v for k,v in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and v in J]
            rows[i]=dict(seed=ss[i],win=win,proof=pr,back=back,stake=stake,tape=tapes[i],error=False,truncated=False,
                         unstamped_at_win=sorted(set(owned)&set(p.get("missing_at_fit",[]))))
            active[i]=False
    assert not active.any() and env.invalid_actions()==0
    stats=dict(checked=adviser.checked,changed=adviser.changed) if after_guard is None else dict(adviser.stats)
    return rows,stats


def evaluate(p,ss):
    return regular_games(p,ss)[0]


def main():
    q=argparse.ArgumentParser();q.add_argument("domain");q.add_argument("--stake",type=int)
    q.add_argument("--parts",type=int,default=16);a=q.parse_args()
    purple=a.domain=="purple";gold=a.domain=="gold";parts=a.parts
    suffix=f"teacher-shop-{parts}"
    if purple:
        base=read(OUT/"stake-6-backbone-first/candidate12.json");d=OUT/("stake-6-"+suffix)
    elif gold:
        old=ROOT/"runs/gold-collection/checkered-route-1";rank=read(old/"decision.json")["results"]
        b=max(rank,key=lambda i:(rank[i]["wins"],rank[i]["potential_carries"]))
        base=read(old/f"candidate{int(b):02}.json");d=ROOT/"runs/gold-collection"/("checkered-"+suffix)
    else:
        from achievement_gate import certified
        if certified(a.domain,a.stake)[0]>=24:return
        count,base=check_gate(a.domain,a.stake);assert count<24 and not base.get("lowrank")
        d=stage_path(a.domain,a.stake)/suffix
    d.mkdir(exist_ok=True)
    student=LAB/f"student-{parts}"
    while not (student/"validation.json").exists():time.sleep(5)
    model=student/"policy.pt";report=read(student/"validation.json")
    assert sig(model)==report["policy"]
    rules=[[.52,.24,2],[.67,.40,2],[.79,.53,1]]
    parent=sha(encode(base));plan=dict(parent=parent,student=report["policy"],rules=rules,fit_games=96,
        source=sig(__file__),ranking="highest number of true terminal wins on fresh training openings")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    scores=[];runner=plasma_games if purple else regular_games
    fit=seeds(f"CROSS-ENGINE-SHOPS-{a.domain}-{a.stake}-{parts}-FIT",96)
    for j,rule in enumerate(rules,1):
        info=dict(file=model.relative_to(ROOT).as_posix(),weight=report["policy"],rule=rule,
                  adviser_code=sig(ROOT/"market_student.py"),runner=plan["source"])
        p=dict(base,market_student=info,initial_attempt=parent)
        cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        file=d/f"train-{j}.json"
        if not file.exists():
            rows,stats=runner(p,fit,True);write(file,rows);write(d/f"train-stats-{j}.json",stats)
        wins=sum(r["win"] for r in read(file));scores.append(wins)
        print("Cross-engine shop fit",a.domain,j,wins,"/96",flush=True)
    best=int(np.argmax(scores))+1;p=read(d/f"candidate{best:02}.json")
    outcome={}
    for label,n in [("A",80 if gold else 64),("B",96 if gold else 80)]:
        if purple:
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        elif gold:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "GOLD-TEACHER-SHOP-B",n)
            ref=old/f"dev-{b}.json" if label=="A" else d/"baseline-B.json"
            if not ref.exists():
                m,c=deploy(base);write(ref,gold_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        else:
            ss=seeds(f"GENERIC-HELD-{a.domain}-{a.stake}-{label}",n)
            ref=d.parent/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
            if not ref.exists():
                ref=d/f"baseline-{label}.json"
                if not ref.exists():
                    m,c=deploy(base);write(ref,episodes(m,c,base,ss)[0])
        f=d/f"held-{label}.json"
        if not f.exists():
            rows,stats=runner(p,ss);write(f,rows);write(d/f"search-{label}.json",stats)
        rows=read(f);prior=read(ref);outcome[label]=paired(rows,prior)
        old_tapes={r["seed"]:r["tape"] for r in prior}
        outcome[label]["changed_games"]=sum(r["tape"]!=old_tapes[r["seed"]] for r in rows)
        if gold:outcome[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rows)
        write(d/"development.json",outcome)
        if outcome[label]["improved"]<=outcome[label]["lost"]:break
    conf=outcome.get("B");good=bool(conf and conf["improved"]>conf["lost"])
    write(d/"decision.json",dict(first={str(best):outcome["A"]},best=best,confirm=conf,qualified=good))
    print("Cross-engine shop validation",a.domain,outcome,flush=True)
    if good and not (gold or purple):
        from achievement_budget_gate import qualify
        if certified(a.domain,a.stake)[0]<24:qualify(a.domain,a.stake,folder=suffix,alternative=evaluate)


if __name__=="__main__":main()
