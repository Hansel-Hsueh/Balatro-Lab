"""Estimate a shop lineup's value by playing the next blind in independent public worlds."""
from functools import lru_cache
import hashlib
import numpy as np
import torch
from az_campaign import ROOT,Actor,K,WEIGHTS,az,read,sig,write
from antezero_agent.runtime import load_model
from purple_branch_fit import OUT,load_games
from purple_exchange_probe import selections
from purple_public_shop import reconstruct
from purple_shop_search import BINARY,critic
import balatro_purple_shop as simulator

OUTCOME=OUT/"next-blind-rollouts-compact-seed"
TAG="PURPLE-PUBLIC-NEXT-BLIND"


@lru_cache(1)
def player():
    model,_,_=load_model(WEIGHTS)
    return Actor(np.zeros(K,np.float32),model,False,np.random.default_rng(5819))


@torch.inference_mode()
def forecast(cases,worlds=4):
    predictions=[np.full((worlds,len(moves)),np.nan) for _,_,moves in cases]
    horizon=[np.full_like(x,np.nan) for x in predictions];survival=[np.full_like(x,np.nan) for x in predictions]
    todo=[];start_obs=[];owners=[]
    for i,(world,label,moves) in enumerate(cases):
        for k in range(worlds):
            root=world.clone()
            salt=hashlib.sha256(f"{TAG}-{label}-{k}".encode()).hexdigest()[:8].upper()
            root.resample_hidden(salt)
            for j,actions in enumerate(moves):
                g=root.clone()
                for cmd in actions:
                    if cmd not in g.legal_codes():break
                    g.step(cmd)
                else:
                    if g.phase!="blind_select" or "select" not in g.legal_codes():continue
                    start_obs.append(g.encode(0,False,True,False));owners.append((i,k,j));g.step("select")
                    if g.is_terminal():
                        horizon[i][k,j]=survival[i][k,j]=float(g.run_won)
                    else:todo.append(((i,k,j),g))
    for off in range(0,len(start_obs),64):
        vals=critic().worth(start_obs[off:off+64])
        for (i,k,j),v in zip(owners[off:off+64],vals):predictions[i][k,j]=v
    del start_obs
    for off in range(0,len(todo),64):
        batch=todo[off:off+64];n=len(batch)
        env=simulator.VecEnv(n,backs=["b_red"],stakes=[6],seed=3417,endless=False,max_ante=8,threads=3,
            play_candidates=8,deck_tokens=False,snapshot_prob=0.,practice_prob=0.,allow_skip=False,build_previews=False,
            order_gain=False,order_label_rate=0.)
        env.install_worlds([g for _,g in batch]);active=np.ones(n,bool)
        final=[];index=[]
        for _ in range(72):
            if not active.any():break
            op,cm,ds,_=player().act(env,active)
            guard=np.asarray(env.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6,1))
            _,done,tr=env.step(guard[:,0].astype(np.int32),guard[:,1].astype(np.uint32),guard[:,2].astype(np.int32))
            assert not np.any(active&tr)
            ends={r[0]:r for r in env.pop_episodes()}
            for x in np.flatnonzero(active&((env.glob_i[:,0]==4)|done)):
                key,_=batch[x];i,k,j=key
                if done[x]:
                    ep=ends[x];assert not ep[9] and not ep[10];horizon[i][k,j]=survival[i][k,j]=float(ep[5])
                else:
                    survival[i][k,j]=1.
                    final.append(env.game(int(x)).encode(0,False,True,False));index.append(key)
                active[x]=False
        assert not env.invalid_actions()
        for x in np.flatnonzero(active):
            i,k,j=batch[int(x)][0];horizon[i][k,j]=survival[i][k,j]=0.
        if final:
            for (i,k,j),v in zip(index,critic().worth(final)):horizon[i][k,j]=v
    return [(a,.55*a+.30*b+.15*c,c) for a,b,c in zip(predictions,horizon,survival)]


def main():
    OUTCOME.mkdir(exist_ok=True);pf=OUTCOME/"plan.json"
    cases=selections(load_games(read(OUT/"plan.json")))
    # Choose by opening hash and include a predeclared set of genuine exchanges.
    swaps=[r for r in cases if len(r[5])==3 or len(r[6])==3]
    simple=[r for r in cases if len(r[5])!=3 and len(r[6])!=3]
    cases=sorted(swaps[:48]+simple[:96]);plan=dict(source=sig(__file__),engine=sig(BINARY),weights=sig(WEIGHTS),
        cases=[r[0] for r in cases],worlds=4,margin=.04,blend=[.55,.30,.15],
        rule="at least 24 confident predictions and >55% correct, no worse than immediate-value accuracy on the same comparisons")
    original=read(OUT/"next-blind-rollouts/plan.json")
    for k in ("cases","worlds","margin","blend","rule"):assert original[k]==plan[k]
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    rows=[];torch.set_num_threads(2)
    for off in range(0,len(cases),8):
        f=OUTCOME/f"batch-{off:03}.json"
        if f.exists():rows+=read(f);continue
        items=[];jobs=[];selected=[]
        for _,seed,back,stake,pre,a,b in cases[off:off+8]:
            g=az.Game(seed,back,stake,False)
            for cmd in pre:g.step(cmd)
            ob=g.encode(0,True,True,False);world=reconstruct(ob,back,stake)
            r=dict(seed=seed,back=back,swap=len(a)==3 or len(b)==3);items.append(r)
            if world:
                label=f"{back}-{stake}-{round(ob['glob_f'][0]*8)}-{round(ob['glob_f'][1]*24)}"
                jobs.append((world,label,[a,b]));selected.append(r)
        for r,(x,blend,clear) in zip(selected,forecast(jobs,4)):
            if not np.isfinite(blend).all():continue
            r.update(immediate=float((x[:,0]-x[:,1]).mean()),blend=float((blend[:,0]-blend[:,1]).mean()),
                     next_blind=float((clear[:,0]-clear[:,1]).mean()))
        write(f,items);rows+=items
    high=[r for r in rows if abs(r.get("blend",0))>=plan["margin"]]
    good=sum(r["blend"]>0 for r in high);direct=sum(r["immediate"]>0 for r in high)
    result=dict(plan=sig(pf),cases=len(rows),comparable=sum("blend" in r for r in rows),confident=len(high),
                selected_winner=good,immediate_winner=direct,eligible=bool(len(high)>=24 and good>.55*len(high) and good>=direct))
    write(OUTCOME/"result.json",result);print(result,flush=True)


if __name__=="__main__":main()
