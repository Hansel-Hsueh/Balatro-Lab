"""Measure full-hand neural continuations on matched Purple or already-cleared Gold runs."""
import argparse
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from achievement_decks import proof
from az_campaign import Actor,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from copy_rescue import Rescue
from copy_session import OUT
from gold_refine import FixedRoute
from gold_route import games as gold_games
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from native_visible import J
from public_neural_round import NeuralRound,options,from_observation


def actors(m,c,p):
    if p.get("gold_route"):
        route=FixedRoute(m,[p["gold_route"]],set(p["missing_at_fit"]))
        a=Actor(p["w"],route,False,np.random.default_rng(5))
        return a,a
    head=Delta();head.restore(p["delta"]);head.eval()
    a=Rescue(p["w"],m,False,np.random.default_rng(0),p["look"],cfg=c,p=p,net=head,stats={})
    return a,a.fast


def evaluate(m,c,p,ss):
    n=len(ss);deck=p.get("back","b_plasma");stake=p["stake"]
    e=make_env(c,num_envs=n,seed=63588,backs=[deck],stakes=[stake],endless=False,max_ante=8,threads=5,
               snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss)
    actor,future=actors(m,c,p);search=NeuralRound(future,deck,stake,tuple(p["neural_round"]))
    active=np.ones(n,bool);rows=[None]*n;marks={};tapes=[[] for _ in ss]
    missing=set(p.get("missing_at_fit",[]))
    for _ in range(2200):
        if not active.any():break
        op,cm,ds,_=actor.act(e,active)
        chosen=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],p.get("level",1)))
        op,cm,ds=chosen[:,0].astype(np.int32),chosen[:,1].astype(np.uint32),chosen[:,2].astype(np.int32)
        groups=[];slots=[]
        for i in np.flatnonzero(active&(e.glob_i[:,0]==1)&(e.glob_f[:,154]==0)&(e.glob_f[:,13]==0)&(e.glob_f[:,0]>=.375)):
            f=e.glob_f[i];opts=e.ops[i,:e.n_ops[i]]
            if opts[op[i],0] not in (3,4,21):continue
            best=np.flatnonzero(opts[:,0]==21)
            if not len(best):continue
            hp=e.ops_f[i,best[0]]
            if hp[2]>=.85 or float(hp[1])*f[5]*5>=1.42:continue
            stamp=(round(float(f[0])*8),round(float(f[1])*24),f[5]<=.205)
            if marks.get(i)==stamp:continue
            marks[i]=stamp
            root=e.game(int(i))
            reconstructed=from_observation(root.encode(0,True,False,False),deck,stake)
            if reconstructed is None:continue
            v,world=reconstructed
            move=actioncode(opts[op[i]],cm[i],ds[i]);alternatives=options(v,move,root.legal_codes())
            if len(alternatives)>1:
                groups.append((v,world,alternatives));slots.append(i)
        for i,group,selected in zip(slots,groups,search.choose(groups)):
            if selected==group[2][0]:continue
            word,mask=selected.split()
            generic=np.flatnonzero(e.ops[i,:e.n_ops[i],0]==(3 if word=="play" else 4))
            assert len(generic)==1
            op[i],cm[i],ds[i]=generic[0],int(mask),0
        snap={}
        for i in np.flatnonzero(active):
            move=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(move)
            if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and e.glob_i[i,0]==1:
                snap[i]=(e.game(int(i)),move)
        _,done,tr=e.step(op,cm,ds);assert not np.any(tr&active)
        ends={z[0]:z for z in e.pop_episodes()};audit=e.audit_last()
        for i in np.flatnonzero(active&done):
            pr=proof(audit[i],snap.get(i));w=verdict(pr);ep=ends[i]
            assert ep[1]==ss[i] and ep[2:4]==(deck,stake) and ep[5]==bool(w) and not ep[9] and not ep[10]
            held=[]
            if w and missing:
                g,ac=snap[i];g.step(ac);assert g.is_terminal() and g.run_won
                held=[value for key,value in g.canonical().items() if key.startswith("jokers.") and key.endswith(".key") and value in J]
            rows[i]=dict(seed=ss[i],back=deck,stake=stake,win=w,ante=pr["before_ante"],tape=tapes[i],proof=pr,
                         error=False,truncated=False,unstamped_at_win=sorted(set(held)&missing))
            active[i]=False
    assert not active.any() and e.invalid_actions()==0
    return rows,dict(search.stats)


def main():
    args=argparse.ArgumentParser();args.add_argument("domain",choices=["purple","gold"]);a=args.parse_args()
    gold=a.domain=="gold"
    if gold:
        prev=ROOT/"runs/gold-collection/checkered-route-1"
        scores=read(prev/"decision.json")["results"]
        k=max(scores,key=lambda k:(scores[k]["wins"],scores[k]["potential_carries"]))
        base=read(prev/f"candidate{int(k):02}.json")
        d=ROOT/"runs/gold-collection/checkered-neural-round"
    else:
        base=read(OUT/"stake-6-backbone-first/candidate12.json")
        d=OUT/"stake-6-neural-round"
    d.mkdir(exist_ok=True)
    sources={f:sig(ROOT/f) for f in ("neural_round_assess.py","public_neural_round.py","native_preview/src/public_world.rs",
                                       ".runtime/balatro_public_rounds.pyd","native_candidates.py",".runtime/balatro_candidate_preview.pyd")}
    p=dict(base,neural_round=[5,12],neural_round_sources=sources)
    plan=dict(parent=sha(encode(base)),candidate=sha(encode(p)),panels=[80,96] if gold else [64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan);write(d/"candidate.json",p)
    m,c=deploy(p);result={}
    for label,n in zip(("A","B"),plan["panels"]):
        if gold:
            ss=seeds("CHECKERED-GOLD-CARRY-DEV-A" if label=="A" else "CHECKERED-GOLD-NEURAL-ROUND-B",n)
            ref=prev/f"dev-{k}.json" if label=="A" else d/"parent-B.json"
            if not ref.exists():
                write(ref,gold_games(m,c,base,ss,[base["gold_route"]],np.zeros(n,int),set(base["missing_at_fit"]),False))
        else:
            ref=OUT/("stake-6-backbone-12-dev" if label=="A" else "stake-6-backbone-12-confirm")/"games01.json"
            ss=read(OUT/"stake-6-selection"/f"panel-{label}.json")["seeds"]
        if not (d/f"games-{label}.json").exists():
            rr,stats=evaluate(m,c,p,ss)
            write(d/f"games-{label}.json",rr);write(d/f"search-{label}.json",stats)
        rr=read(d/f"games-{label}.json");result[label]=paired(rr,read(ref))
        if gold:result[label]["potential_carries"]=sum(len(r["unstamped_at_win"]) for r in rr)
        write(d/"development.json",result);print("Neural round assessment",a.domain,label,result[label],flush=True)
        if result[label]["improved"]<=result[label]["lost"]:break
    confirmed="B" in result and result["B"]["improved"]>result["B"]["lost"]
    write(d/"decision.json",dict(confirmed=confirmed,results=result))


if __name__=="__main__":main()
