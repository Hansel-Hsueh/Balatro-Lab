"""Compare legal joker moves immediately before the already selected scoring hand."""
import argparse
from collections import Counter
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import check_gate,episodes,proof,stage_path
from az_campaign import Actor,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from copy_session import OUT
from gold_route import games as gold_games
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from native_hand_preview import arguments
from native_visible import J
from neural_round_assess import actors
from sim_public_view import round_view
from balatro_order_preview import clean_order


def propose(v,mask,legal):
    if len(v.get("jokers") or []) not in range(2,7) or v.get("current")=="bl_pillar":return None
    args=arguments(v)
    if args is None:return None
    return next(((i,j) for i,j in clean_order(*args,mask) if (i,j) in legal),None)


def evaluate(m,c,p,ss):
    back=p.get("back","b_plasma");stake=p["stake"];n=len(ss)
    advanced=back=="b_plasma" or bool(p.get("gold_route"))
    e=make_env(c,num_envs=n,seed=8921,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=5,
               snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=advanced)
    e.set_seeds(list(range(n)),ss)
    actor=actors(m,c,p)[0] if advanced else Actor(p["w"],m,False,np.random.default_rng(5))
    active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in ss];pending={};stats=Counter()
    for _ in range(1850):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active)
        if advanced:
            mv=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],p.get("level",1)))
            op,cm,ds=mv[:,0].astype(np.int32),mv[:,1].astype(np.uint32),mv[:,2].astype(np.int32)
        for i in np.flatnonzero(active&(e.glob_i[:,0]==1)):
            opts=e.ops[i,:e.n_ops[i]];f=e.glob_f[i]
            ids=e.tok_i[i,:e.n_tokens[i]]
            hand=tuple(map(tuple,ids[ids[:,0]==1,:7].tolist()))
            stamp=(round(float(f[0])*8),round(float(f[1])*24),round(float(f[21])*4),round(float(f[22])*4),hand)
            follow=pending.pop(i,None)
            if follow and stamp==follow[0]:
                raw=np.flatnonzero(opts[:,0]==3)
                if len(raw)==1:
                    op[i],cm[i],ds[i]=raw[0],follow[1],0
                    stats["played_after_drag"]+=1
                    continue
            if opts[op[i],0] not in (21,3) or f[154] or not np.any(opts[:,0]==17):continue
            if opts[op[i],0]==21 and e.ops_f[i,op[i],2]>=.999:continue
            mask=(int(opts[op[i],5])|int(cm[i]))&0xffffffff
            legal={(int(r[7]),j):ix for ix,r in enumerate(opts) if r[0]==17 for j in range(int(r[6])) if j!=r[7]}
            g=e.game(int(i));v=round_view(g.encode(0,False,False,False),back,stake)
            if not v:continue
            chosen=propose(v,mask,legal);stats["checked"]+=1
            if chosen:
                op[i],cm[i],ds[i]=legal[chosen],0,chosen[1]
                pending[i]=(stamp,mask);stats["dragged"]+=1
        before={}
        for i in np.flatnonzero(active):
            ac=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(ac)
            if e.glob_f[i,0]==1 and e.glob_f[i,29] and e.glob_i[i,0]==1:
                before[i]=(e.game(int(i)),ac)
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
        ends={r[0]:r for r in e.pop_episodes()};aud=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(aud[i],before.get(i));w=verdict(pr);ep=ends[i]
            assert ep[1]==ss[i] and ep[2:4]==(back,stake) and ep[5]==bool(w) and not ep[9] and not ep[10]
            owned=[]
            if p.get("gold_route") and w:
                g,ac=before[i];g.step(ac);assert g.is_terminal() and g.run_won
                owned=[v for k,v in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and v in J]
            rows[i]=dict(seed=ss[i],back=back,stake=stake,win=w,proof=pr,tape=tapes[i],error=False,truncated=False,
                         unstamped_at_win=sorted(set(owned)&set(p.get("missing_at_fit",[]))))
            active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows,dict(stats)


def main():
    q=argparse.ArgumentParser();q.add_argument("domain");q.add_argument("--stake",type=int);a=q.parse_args()
    gold=a.domain=="gold";plasma=a.domain=="purple"
    if gold:
        previous=ROOT/"runs/gold-collection/checkered-route-1";s=read(previous/"decision.json")["results"]
        k=max(s,key=lambda i:(s[i]["wins"],s[i]["potential_carries"]));base=read(previous/f"candidate{int(k):02}.json")
        directory=ROOT/"runs/gold-collection/checkered-joker-order"
    elif plasma:
        base=read(OUT/"stake-6-backbone-first/candidate12.json");directory=OUT/"stake-6-joker-order"
    else:
        count,base=check_gate(a.domain,a.stake);assert count<24 and not base.get("lowrank")
        directory=stage_path(a.domain,a.stake)/"joker-order-1"
    directory.mkdir(exist_ok=True)
    source={f:sig(ROOT/f) for f in ["order_study.py",".runtime/balatro_order_preview.pyd","native_hand_preview.py","sim_public_view.py"]}
    p=dict(base,clean_order_source=source,initial_attempt=sha(encode(base)));plan=dict(parent=sha(encode(base)),candidate=sha(encode(p)))
    if (directory/"plan.json").exists():assert plan==read(directory/"plan.json")
    else:write(directory/"candidate01.json",p);write(directory/"plan.json",plan)
    m,c=deploy(p);results={}
    for label,n in [("A",80 if gold else 64),("B",96 if gold else 80)]:
        if gold:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "CHECKERED-CLEAN-ORDER-CONFIRM-B",n)
            ref=previous/f"dev-{k}.json" if label=="A" else directory/"baseline-B.json"
            if not ref.exists():write(ref,gold_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        elif plasma:
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
        else:
            ss=seeds(f"GENERIC-HELD-{a.domain}-{a.stake}-{label}",n)
            ref=directory.parent/"budget-1"/("baseline-dev.json" if label=="A" else "baseline-confirm.json")
            if not ref.exists():
                ref=directory/f"baseline-{label}.json"
                if not ref.exists():write(ref,episodes(m,c,base,ss)[0])
        fp=directory/f"held-{label}.json"
        if not fp.exists():
            rows,stats=evaluate(m,c,p,ss);write(fp,rows);write(directory/f"search-{label}.json",stats)
        rr=read(fp);results[label]=paired(rr,read(ref))
        if gold:results[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rr)
        write(directory/"development.json",results)
        print("Joker order comparison",a.domain,label,results[label],flush=True)
        if results[label]["improved"]<=results[label]["lost"]:break
    confirmation=results.get("B")
    write(directory/"decision.json",dict(first={"1":results["A"]},best=1,confirm=confirmation,
          qualified=bool(confirmation and confirmation["wins"]>confirmation["baseline"])))


if __name__=="__main__":main()
