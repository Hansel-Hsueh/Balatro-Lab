"""Price an extra discard while a visible hand is already sufficient to win the blind."""
from collections import Counter
import numpy as np
from native_hand_preview import visible_scores
from native_visible import CENTER
from public_neural_round import from_observation
from sim_public_view import signed_exp


PAYERS={"j_mail","j_trading","j_faceless","j_burnt","j_castle","j_yorick","j_hit_the_road"}
CHIPS={CENTER[k] for k in ("j_square","j_wee","j_runner","j_castle")}
MULT={CENTER[k] for k in ("j_ride_the_bus","j_trousers","j_green_joker")}


def worth(world,target,ante,plasma):
    if world.phase!="round_eval" or world.chips<target:return None
    obs=world.encode(0,False,False,False)
    ids=obs["tok_i"][:int(obs["n_tokens"])];vals=obs["tok_f"][:len(ids)]
    future=9-ante
    result=world.dollars+float(obs["glob_f"][24])*10+3.25*int(np.sum(ids[:,0]==3))
    for t in np.flatnonzero(ids[:,0]==2):
        key=int(ids[t,1])
        if key in CHIPS:result+=future*(.065 if plasma else .035)*signed_exp(vals[t,6])
        if key in MULT:result+=future*(.11 if plasma else .30)*signed_exp(vals[t,4])
        if key==CENTER["j_yorick"]:result+=future*1.5*signed_exp(vals[t,5])
    levels=np.flatnonzero(ids[:,0]==10)
    result+=1.7*sum(float(vals[x,0])*10 for x in levels)
    return float(result)


def candidates(v,played,legal):
    hand=v["hand"];jokers={j.get("key") for j in v.get("jokers") or [] if not j.get("debuff")}
    unknown=v.get("deck_catalog") or []
    premium=any(c.get("unplayed",0) and (c.get("seal")=="Blue" or c.get("key")=="m_gold") for c in unknown)
    if not premium and not jokers.intersection(PAYERS) and not any(c.get("seal")=="Purple" for c in hand):return []
    needed=v["blind"]-v["chips"]
    win_masks=[]
    mask=played
    while mask:
        if f"play {mask}" in legal:win_masks.append(mask)
        mask=(mask-1)&played
    scored=visible_scores(v,win_masks,6)
    if not scored:return []
    safe=[mask for mask,mean,lo,hi,chance in scored if chance==1 and lo>=needed]
    if played not in safe:return []
    protected=min(safe,key=lambda mask:(mask.bit_count(),-int(mask==played),mask))
    mail={str(j.get("rank")) for j in v.get("jokers") or [] if j.get("key")=="j_mail"}
    cast={j.get("suit") for j in v.get("jokers") or [] if j.get("key")=="j_castle"}
    def value(i):
        c=hand[i];rank=str(c.get("rank"))
        return (4*(c.get("seal")=="Purple")+3.5*(rank in mail)+.6*(c.get("suit") in cast)
                +.8*("j_faceless" in jokers and rank in ("Jack","Queen","King"))
                -4*(c.get("seal")=="Blue")-5*(c.get("key")=="m_gold")-2*(c.get("key")=="m_steel"))
    pool=sorted([i for i in range(len(hand)) if not protected&(1<<i)],key=lambda i:(-value(i),i))
    out=[]
    for n in (1,3,5):
        picked=pool[:min(n,len(pool),v["draw_n"])]
        mask=sum(1<<i for i in picked)
        if mask and mask not in out and f"discard {mask}" in legal:out.append(mask)
    return out


def after_discard(world,mask,ante,plasma,target):
    g=world.clone();g.step(f"discard {mask}")
    if g.phase!="round":return None
    d=g.encode(8,False,False,False)
    top=np.flatnonzero(d["ops"][:int(d["n_ops"]),0]==21)
    if not len(top) or d["ops_f"][top[0],2]<.999:return None
    hand=int(d["ops"][top[0],5])&0xffffffff
    g.step(f"play {hand}")
    return worth(g,target,ante,plasma)


def decide(v,world,played,legal,threshold):
    valid=set(world.legal_codes())
    if f"play {played}" not in valid:return None,0
    available=candidates(v,played,legal & valid)
    if not available:return None,0
    ante=v["ante"];plasma=v["deck"]=="b_plasma";target=v["blind"]
    evaluated=0
    def trials(options,phase,n):
        nonlocal evaluated
        scores={m:[] for m in options};alive=set(options)
        for w in range(n):
            g=world.clone();g.resample_hidden(f"SPARE-{phase}-{ante}-{v['round']}-{v['hands']}-{w}")
            before=g.clone();before.step(f"play {played}")
            baseline=worth(before,target,ante,plasma)
            if baseline is None:return {}
            for mask in list(alive):
                outcome=after_discard(g,mask,ante,plasma,target)
                evaluated+=1
                if outcome is None:alive.remove(mask)
                else:scores[mask].append(outcome-baseline)
            if not alive:break
        return {m:np.array(scores[m]) for m in sorted(alive) if len(scores[m])==n}
    first=trials(available,"screen",4)
    leads=sorted((m for m,d in first.items() if d.mean()>.4),key=lambda m:-first[m].mean())[:2]
    if not leads:return None,evaluated
    confirm=trials(leads,"verify",12)
    best_gain=threshold;best=None
    for mask,d in confirm.items():
        gain=float(d.mean()-.55*d.std()/np.sqrt(len(d)))
        if gain>best_gain:best=mask;best_gain=gain
    return best,evaluated


class SpareDiscard:
    def __init__(self,threshold=.85):
        self.threshold=threshold
        self.pending={};self.examined={};self.stats=Counter()

    def apply(self,e,active,op,cm,ds,back,stake):
        slots=np.flatnonzero(active & (e.glob_i[:,0]==1) & (e.glob_f[:,154]==0) & (e.glob_f[:,13]==0))
        for i in slots:
            f=e.glob_f[i];ops=e.ops[i,:e.n_ops[i]]
            stamp=(round(float(f[0])*8),round(float(f[1])*24))
            if self.pending.pop(i,None)==stamp:
                top=np.flatnonzero(ops[:,0]==21)
                if len(top) and e.ops_f[i,top[0],2]>=.999:
                    op[i],cm[i],ds[i]=top[0],0,0
                    self.stats["confirmed_finish"]+=1
                continue
            if (self.examined.get(i)==stamp or f[6]<.19 or f[18]<=0 or (f[0]>=1 and f[29]) or
                    ops[op[i],0]!=21 or e.ops_f[i,op[i],2]<.999):continue
            g=e.game(int(i));context=from_observation(g.encode(0,True,False,False),back,stake)
            if context is None:continue
            self.examined[i]=stamp;v,world=context
            available=set(g.legal_codes())
            mask,n=decide(v,world,int(ops[op[i],5])&0xffffffff,available,self.threshold)
            if n:
                self.stats["eligible"]+=1;self.stats["hypothetical_discards"]+=n
            if mask is not None:
                generic=np.flatnonzero(ops[:,0]==4)
                assert len(generic)==1 and f"discard {mask}" in available
                op[i],cm[i],ds[i]=generic[0],mask,0;self.pending[i]=stamp
                self.stats["changed"]+=1
