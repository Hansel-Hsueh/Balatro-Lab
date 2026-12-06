"""Assess a round search learned around the already trained deck policy, with independent rechecks."""
import argparse
from collections import Counter
import numpy as np

from achievement_decks import stage_path,check_gate,episodes,proof
from az_campaign import ROOT,Actor,az,actioncode,make_env,read,seeds,sig,write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode,sha,verdict
from public_round_policy import search_action
from sim_public_view import round_view


def fingerprint():
    return {k:sig(ROOT/k) for k in ("achievement_tactics.py","public_round_policy.py","native_hand_preview.py",
               "sim_public_view.py","native_market_preview.py",".runtime/balatro_round_preview.pyd")}


def evaluate(p,ss):
    m,c=deploy(p);n=len(ss);deck,stake=p["back"],p["stake"]
    e=make_env(c,num_envs=n,seed=9144,backs=[deck],stakes=[stake],endless=False,max_ante=8,threads=5,
               snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
    e.set_seeds(list(range(n)),ss);active=np.ones(n,bool);actors=Actor(p["w"],m,False,np.random.default_rng(1))
    tapes=[[] for _ in ss];rows=[None]*n;marks={};stats=Counter()
    while active.any():
        op,cm,dst,_=actors.act(e,active)
        selected=e.ops[np.arange(n),op];end_audit={}
        for i in np.flatnonzero(active):
            row=selected[i];f=e.glob_f[i];ac=actioncode(row,cm[i],dst[i])
            if row[0] in (3,4,21) and f[154]==0:
                targets=np.flatnonzero(e.ops[i,:e.n_ops[i],0]==21)
                if len(targets):
                    best=e.ops_f[i,targets[0]]
                    phase=int(f[5]<.21)
                    mark=(round(float(f[0])*8),round(float(f[1])*24),phase)
                    at_risk=best[1]*f[5]*5<1.40 and best[2]<.95
                    if at_risk and marks.get(i)!=mark:
                        marks[i]=mark
                        g=e.game(int(i));raw=g.encode(0,True,False,False);v=round_view(raw,deck,stake)
                        if v is not None:
                            picked=search_action(v,ac,g.legal_codes(),p["round_policy"])
                            stats["evaluated"]+=1
                            if picked!=ac:
                                word,mask=picked.split();candidates=np.flatnonzero(e.ops[i,:e.n_ops[i],0]==(3 if word=="play" else 4))
                                assert len(candidates)==1
                                op[i],cm[i],dst[i]=candidates[0],int(mask),0;ac=picked
                                stats["changed"]+=1
            tapes[i].append(ac)
            if row[0]==6 and f[0]==1 and f[29]:end_audit[i]=(e.game(int(i)),ac)
        _,done,tr=e.step(op,cm,dst);ends={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        assert not np.any(tr&active)
        for i in np.flatnonzero(active&done):
            end=ends[i];pr=proof(last[i],end_audit.get(i));w=verdict(pr)
            assert end[1]==ss[i] and end[2:4]==(deck,stake) and end[5]==bool(w) and not end[9] and not end[10]
            rows[i]=dict(seed=ss[i],win=w,proof=pr,back=deck,stake=stake,truncated=False,error=False,tape=tapes[i])
            active[i]=False
    assert e.invalid_actions()==0
    print("Round choices",dict(stats),flush=True)
    return rows


def main():
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int);a=q.parse_args()
    count,base=check_gate(a.back,a.stake);assert count<24
    d=stage_path(a.back,a.stake)/"round-search-1";d.mkdir(exist_ok=True)
    p=dict(base,round_policy=[6,16],tactical_source=fingerprint(),initial_attempt=sha(encode(base)))
    cp=d/"candidate01.json"
    if cp.exists():assert read(cp)==p
    else:write(cp,p)
    m,c=deploy(base);result={}
    for lab,n in [("A",64),("B",80)]:
        cohort=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-{lab}",n)
        baseline=d/f"baseline-{lab}.json";candidate=d/f"study-{lab}.json"
        if not baseline.exists():write(baseline,episodes(m,c,base,cohort)[0])
        if not candidate.exists():write(candidate,evaluate(p,cohort))
        outcome=paired(read(candidate),read(baseline));result[lab]=outcome
        print("Tactical comparison",a.back,a.stake,lab,outcome,flush=True)
        if outcome["improved"]<=outcome["lost"]:break
    qualified="B" in result and result["B"]["improved"]>result["B"]["lost"]
    decision=dict(first={"1":result["A"]},best=1,confirm=result.get("B"),qualified=qualified)
    write(d/"decision.json",decision)
    if qualified:
        from achievement_budget_gate import qualify
        qualify(a.back,a.stake,folder="round-search-1",alternative=evaluate)


if __name__=="__main__":main()
