"""Fill model market features from the same build-preview rules used in training."""
from pathlib import Path
import sys
import numpy as np
from native_hand_preview import arguments, EDITIONS,SEALS,SUITS
from native_visible import E,J,C,V,R

sys.path.insert(0,str(Path(__file__).resolve().parent/".runtime"))
from balatro_market_preview import build_features


def front(c):
    return [SUITS.index(c["suit"]) if c["key"]!="m_stone" else 0,
            R.index(str(c["rank"])) if c["key"]!="m_stone" else 0,E.index(c["key"]),
            EDITIONS.index(c.get("edition")),SEALS.index(c.get("seal")),c.get("perma_bonus",0)]


def apply_market(v,obs):
    phase=int(obs["glob_i"][0])
    catalog=v.get("deck_catalog") or []
    if phase not in (0,2,3) or not catalog:return False
    boss=v["blinds"][2]
    pool=[]
    for c in catalog:
        if c.get("key") not in E:return False
        pool.extend([front(c)]*c["n"])
    if len(pool)!=v["total_n"] or not pool:return False
    draft=dict(v,hand=[catalog[0]],current=boss["key"],blind=boss["target"],chips=0,
               draw_n=len(pool)-1,disabled=False)
    args=arguments(draft)
    if args is None:return False
    back,stake,blind,numbers,_,jokers,hands=args
    items=[]
    for zone,label in [(3,"consumables"),(4,"shop"),(5,"vouchers"),(7,"pack")]:
        for c in v.get(label) or []:
            key=c.get("key")
            if key not in E and key not in J and key not in C and key not in V:return False
            fc=front(c) if key in E else [0.]*6
            items.append((zone,key,[c.get("cost",0),EDITIONS.index(c.get("edition")),
                                    bool(c.get("eternal")),bool(c.get("rental")),*fc]))
    try:
        caps,values=build_features(back,stake,blind,numbers,jokers,hands,sorted(pool),phase,
                                   [b.get("status","Upcoming") for b in v["blinds"]],list(v.get("used") or []),items)
    except ValueError:
        return False
    ids=obs["tok_i"][:int(obs["n_tokens"])]
    obs["glob_f"][33]=1;obs["glob_f"][155:161]=caps
    for zone in (2,3,4,5,7):
        obs["tok_f"][np.flatnonzero(ids[:,0]==zone),26:30]=0
    for zone,slot,values4 in values:
        ix=np.flatnonzero((ids[:,0]==zone)&(ids[:,7]==slot))
        assert len(ix)==1
        obs["tok_f"][ix[0],26:30]=values4
    return True
