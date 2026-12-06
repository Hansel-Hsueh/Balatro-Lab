"""Evaluate play and discard choices to the end of a blind with the trained policy."""
from collections import Counter
import math
import numpy as np
from native_candidates import training_shortlist
from native_hand_preview import EDITIONS,SEALS,SUITS,arguments
from native_market_preview import front
from native_visible import B,E,R
from sim_public_view import round_view,signed_exp
import balatro_public_rounds as simulator


def from_observation(d,back,stake):
    v=round_view(d,back,stake)
    if not v or d["glob_f"][13]>0 or d["glob_i"][4]<=0:return None
    ids=d["tok_i"][:int(d["n_tokens"])]
    vals=d["tok_f"][:len(ids)]
    piles=[]
    for zone in (11,12):
        pile=[]
        for t in np.flatnonzero(ids[:,0]==zone):
            c=ids[t]
            if c[1]!=1:return None
            stone=c[4]==E.index("m_stone")
            pile.append((0 if stone else int(c[2]-1),0 if stone else int(c[3]-2),int(c[4]),
                         int(c[5]),int(c[6]),round(signed_exp(vals[t,9]))))
        piles.append(sorted(pile))
    return assemble(v,piles,B[d["glob_i"][4]-1],round(float(d["glob_f"][12])*2))


def from_native(v):
    if v.get("consumables") or not v.get("deck_catalog") or not v.get("blinds"):return None
    total=Counter();remaining=Counter()
    for c in v["deck_catalog"]:
        x=tuple(front(c));total[x]+=c["n"];remaining[x]+=c["unplayed"]
    if any(c.get("hidden") for c in v.get("hand") or []):return None
    spent=total.copy()
    spent.subtract(remaining)
    spent.subtract(tuple(front(c)) for c in v.get("hand") or [])
    if any(n<0 for n in spent.values()):return None
    piles=[sorted(remaining.elements()),sorted(spent.elements())]
    return assemble(v,piles,v["blinds"][2]["key"],v["cons_limit"])


def assemble(v,piles,boss,slots):
    args=arguments(v)
    if args is None or v["current"]=="bl_pillar" or len(piles[0])!=v["draw_n"]:return None
    if len(piles[0])+len(piles[1])+len(v["hand"])!=v["total_n"]:return None
    return v,simulator.public_round(*args,*piles,boss,slots)


def options(v,current,legal):
    allowed=set(legal)
    if current not in allowed or not current.startswith(("play ","discard ")):return []
    plays={int(s.split()[1]) for s in allowed if s.startswith("play ")}
    top=training_shortlist(v,plays)
    if not top:return []
    result=[current]
    def add(s):
        if s in allowed and s not in result:result.append(s)
    for mask,*_ in top[:3]:add(f"play {mask}")
    hand=v["hand"]
    if v["discards"]<=0:return result
    ranks={};suits={};forced=0
    for i,c in enumerate(hand):
        if c.get("forced"):forced|=1<<i
        if c.get("key")=="m_stone":continue
        ranks.setdefault(str(c["rank"]),[]).append(i)
        suits.setdefault(c["suit"],[]).append(i)
    candidates=[]
    for inds in suits.values():
        if 2<=len(inds)<=4:candidates.append((len(inds)+.4,inds))
    pairs=sorted((group for group in ranks.values() if len(group)>=2),key=len,reverse=True)
    for inds in pairs:candidates.append((len(inds)+.55,inds))
    if len(pairs)>=2:candidates.append((4.6,pairs[0]+pairs[1]))
    ranks_in_order=[R[-1]]+R
    for offset in range(len(ranks_in_order)-4):
        keep=[ranks[k][0] for k in ranks_in_order[offset:offset+5] if k in ranks]
        if 3<=len(keep)<=4:candidates.append((len(keep)+.25,keep))
    candidates.append((3.65,[i for i in range(len(hand)) if top[0][0]&(1<<i)]))
    weight=lambda i: (hand[i].get("seal")=="Blue" or hand[i].get("key") in ("m_steel","m_gold"),
                      R.index(str(hand[i]["rank"])) if str(hand[i].get("rank")) in R else 0)
    for _,keep in sorted(candidates,key=lambda pair:-pair[0]):
        mask=forced
        for i in sorted(range(len(hand)),key=weight):
            if i not in keep and mask.bit_count()<5:mask|=1<<i
        add(f"discard {mask}")
        if len(result)>=8:break
    return result


def endpoint(g):
    if g.is_terminal():return int(g.run_won)
    return 1 if g.phase=="round_eval" else None


class NeuralRound:
    def __init__(self,policy,back,stake,worlds=(5,12)):
        self.policy=policy
        self.back,self.stake=back,stake
        self.screen,self.confirm=worlds
        self.stats=Counter()

    def trials(self,groups,choices,n,stream):
        jobs=[];result={}
        for i,((v,g,moves),ix) in enumerate(zip(groups,choices)):
            for w in range(n):
                common=g.clone()
                common.resample_hidden(f"NEURBLIND-{stream}-{v['ante']}-{v['round']}-{v['hands']}-{v['discards']}-{w}")
                for j in ix:
                    branch=common.clone()
                    branch.step(moves[j])
                    outcome=endpoint(branch);key=(i,j,w)
                    if outcome is None:jobs.append((key,branch))
                    else:result[key]=outcome
        for offset in range(0,len(jobs),100):
            part=jobs[offset:offset+100];k=len(part)
            e=simulator.VecEnv(k,backs=[self.back],stakes=[self.stake],seed=1191,endless=False,max_ante=8,
                               threads=4,play_candidates=8,deck_tokens=False,snapshot_prob=0.,allow_skip=False,
                               build_previews=False,order_gain=False,order_label_rate=0.)
            e.install_worlds([job[1] for job in part])
            active=np.ones(k,bool)
            for _ in range(60):
                if not active.any():break
                op,cm,ds,_=self.policy.act(e,active)
                _,done,tr=e.step(op,cm,ds)
                assert not np.any(tr&active)
                ep={r[0]:r for r in e.pop_episodes()}
                settled=(e.glob_i[:,0]==4)|done
                for s in np.flatnonzero(active&settled):
                    if done[s]:
                        assert not ep[s][9] and not ep[s][10]
                        outcome=int(ep[s][5])
                    else:outcome=1
                    result[part[s][0]]=outcome;active[s]=False
            # An imaginary policy can endlessly rearrange jokers. It earns
            # no blind clear if it spends the bounded horizon without one.
            for s in np.flatnonzero(active):result[part[s][0]]=0
            assert e.invalid_actions()==0
        self.stats[stream+"_branches"]+=len(result)
        return result

    def choose(self,groups):
        answers=[g[2][0] for g in groups]
        if not groups:return answers
        self.stats["positions"]+=len(groups)
        first=self.trials(groups,[range(len(g[2])) for g in groups],self.screen,"rank")
        entries=[];contenders=[];indices=[]
        for i,g in enumerate(groups):
            count=lambda j:sum(first[i,j,w] for w in range(self.screen))
            choices=[j for j in range(1,len(g[2])) if count(j)>count(0)]
            if choices:
                js=sorted(choices,key=lambda j:-count(j))[:2]
                indices.append(i);entries.append(g);contenders.append([0]+js)
        second=self.trials(entries,contenders,self.confirm,"verify")
        for k,(i,group,js) in enumerate(zip(indices,entries,contenders)):
            best=(0,0)
            for j in js[1:]:
                delta=[second[k,j,w]-second[k,0,w] for w in range(self.confirm)]
                net=sum(delta)
                if net>=2 and delta.count(1)>=2*delta.count(-1)+1 and net>best[0]:best=(net,j)
            if best[1]:
                answers[i]=group[2][best[1]]
                self.stats["changed"]+=1
        return answers
