"""Use public deck composition and independent imagined hands for native decisions."""
import hashlib
import itertools
import math

import numpy as np
from copy_score import score
from native_hand_preview import EDITIONS, SEALS, SUITS, visible_scores
from native_visible import E, R


def apply_counts(v, obs):
    catalog=v.get("deck_catalog")
    if not catalog:
        return obs
    f=obs["glob_f"]
    f[80:151]=0.
    outside=np.zeros(52,np.float32)
    for c in catalog:
        count=c["unplayed"]
        if c["key"]!="m_stone":
            index=SUITS.index(c["suit"])*13+R.index(str(c["rank"]))
            f[80+index]+=.5*count
            outside[index]+=.5*(c["n"]-count)
        f[132+E.index(c["key"])]+=.1*count
        f[141+EDITIONS.index(c.get("edition"))]+=.1*count
        f[146+SEALS.index(c.get("seal"))]+=.1*count
    if v["state"]=="SELECTING_HAND":
        for c in v["hand"]:
            if c.get("suit") in SUITS and str(c.get("rank")) in R:
                outside[SUITS.index(c["suit"])*13+R.index(str(c["rank"]))]-=.5
        f[161:213]=outside.clip(0)
        f[19]=max(0,v["total_n"]-v["draw_n"]-len(v["hand"]))/52
    f[36]=0 if v["deck"]=="b_green" else v.get("interest_amount",1)
    f[41]=v.get("shop_slots",2)/2
    from native_history import fill
    return fill(v,obs)


def draw_pool(v):
    return [c for c in v.get("deck_catalog",[]) for _ in range(c["n"])]


def sample_round(v,jokers,cash,order,boss,goal):
    """Play the sampled hand sequence to a common boss threshold. All draws
    are from the public deck multiset shuffled by the independent caller."""
    n=v.get("hand_limit",8)
    limit=v.get("base_hands",4)
    disc=v.get("base_discards",2)
    keys=[j["key"] for j in jokers]
    if "j_burglar" in keys:
        limit+=3
        disc=0
    if boss=="bl_needle" and "j_chicot" not in keys:
        limit=1
    if boss=="bl_manacle" and "j_chicot" not in keys:
        n-=1
    n=max(1,min(12,n,len(order)))
    pile=list(order)
    hand=pile[:n];del pile[:n]
    chips=0
    played={}
    levels={k:dict(h) for k,h in v["levels"].items()}
    debuff={"bl_head":"Hearts","bl_goad":"Spades","bl_window":"Diamonds","bl_club":"Clubs"}.get(boss)
    for h in range(limit):
        if not hand:
            break
        visible=[dict(c,debuff=(c.get("suit")==debuff and debuff is not None) or
                      (boss=="bl_plant" and c.get("rank") in ("Jack","Queen","King")))
                 if "j_chicot" not in keys else c for c in hand]
        state=dict(v,hand=visible,jokers=jokers,current=boss,blind=goal,chips=chips,hands=limit-h,
                   discards=disc,hands_played=h,discards_used=0,played_hands=played,levels=levels,
                   draw_n=len(pile),disabled=("j_chicot" in keys),money=cash,state="SELECTING_HAND")
        masks=[sum(1<<i for i in ix) for take in range(1,min(5,len(hand))+1)
               for ix in itertools.combinations(range(len(hand)),take)]
        results=visible_scores(state,masks,2)
        if results:
            mask,pts,_,_,_=max(results,key=lambda r:(r[4],r[1],-r[0].bit_count()))
            typ=score(state,mask)[1]
        else:
            pts,mask,typ=max((s,m,t) for m in masks for s,t in [score(state,m)])
        chips+=pts
        if chips>=goal:return True
        played[typ]=played.get(typ,0)+1
        if typ in levels:levels[typ]["played"]+=1
        hand=[c for i,c in enumerate(hand) if not mask>>i&1]
        count=max(0,n-len(hand))
        hand.extend(pile[:count]);del pile[:count]
    return bool("j_mr_bones" in keys and chips>=goal*.25)


class NativeShopRescue:
    """Transfer the incumbent's paired screen/confirmation rule to the visible
    native game. Evaluate explicit joker buys and swaps against keeping the
    build. Unknown future shop stock is left to the ordinary trained policy."""
    def __init__(self,worlds):
        self.worlds=worlds
        self.last=None
        self.pending=None

    def choose(self,v,action,risk):
        if v["state"]!="SHOP":
            return action
        legal=set(v.get("legal") or [])
        shop=v.get("shop") or []
        held=v.get("jokers") or []
        if self.pending:
            rnd,stock,index,expected=self.pending;self.pending=None
            if (v["round"]==rnd and [j.get("key") for j in held]==expected and index<len(shop)
                    and shop[index].get("key")==stock and f"buy {index}" in legal):
                return f"buy {index}"
        if (action!="end_shop" or v["ante"]<2 or self.last==v["ante"] or v["money"]<6 or
                not v.get("deck_catalog") or risk>1.15 or any(j.get("hidden") for j in held)):
            return action
        boss=v["blinds"][2]
        goal=boss.get("target",0)
        if not goal:
            return action
        pool=draw_pool(v)
        choices=[(action,held,v["money"],None)]
        for index,c in enumerate(shop):
            if not c.get("key","").startswith("j_"):
                continue
            cost=c.get("cost",0)
            if f"buy {index}" in legal:
                choices.append((f"buy {index}",held+[c],v["money"]-cost,None))
            elif len(held)>=v["joker_limit"]:
                for i,old in enumerate(held):
                    sell=f"sell_joker {i}"
                    cash=v["money"]+old.get("sell_cost",0)-cost
                    if sell not in legal or cash<v.get("bank",0) or old.get("key") in ("j_blueprint","j_brainstorm","j_mr_bones"):
                        continue
                    after=held[:i]+held[i+1:]
                    choices.append((sell,after+[c],cash,(v["round"],c["key"],index,[j["key"] for j in after])))
        if len(choices)<2:return action
        self.last=v["ante"]
        def trials(tag,n,indices):
            digest=hashlib.sha256(f"native-rescue/{tag}/{v['ante']}/{v['round']}".encode()).digest()
            rng=np.random.default_rng(int.from_bytes(digest[:8],"little"))
            values={j:[] for j in indices}
            for _ in range(n):
                cards=[pool[k] for k in rng.permutation(len(pool))]
                for j in indices:
                    _,js,cash,_=choices[j]
                    values[j].append(int(sample_round(v,js,cash,cards,boss["key"],goal)))
            return values
        screen,confirm=self.worlds
        before=trials("screen",screen,range(len(choices)))
        best=max(before,key=lambda j:sum(before[j]))
        if best==0 or sum(before[best])<=sum(before[0]):return action
        after=trials("confirm",confirm,[0,best])
        gain=np.array(after[best])-np.array(after[0])
        if gain.sum()>=2 and np.sum(gain>0)>=2*np.sum(gain<0)+1:
            action,_,_,self.pending=choices[best]
        return action
