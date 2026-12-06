"""Read only player-observable encoder columns from a simulation round."""
from collections import Counter
import math
import numpy as np

from native_hand_preview import EDITIONS, SEALS, SUITS
from native_visible import B, E, H, J, R


def signed_exp(x):
    return math.copysign(math.expm1(abs(float(x))),x)


def round_view(d,deck,stake):
    f=d["glob_f"];gi=d["glob_i"];n=int(d["n_tokens"])
    ids=d["tok_i"][:n];val=d["tok_f"][:n]
    def face(i):
        row=ids[i]
        if row[1]!=1:return {"hidden":True}
        c=dict(key=E[row[4]],edition=EDITIONS[row[5]],seal=SEALS[row[6]],debuff=bool(val[i,0]),
               forced=bool(val[i,19]),perma_bonus=round(signed_exp(val[i,9])))
        if c["key"]!="m_stone":
            c.update(rank=R[row[3]-2],suit=SUITS[row[2]-1])
        return c
    hand=[face(i) for i in np.flatnonzero(ids[:,0]==1)]
    jokers=[]
    for i in np.flatnonzero(ids[:,0]==2):
        row=ids[i];z=val[i]
        if not 2<=row[1]<152:
            jokers.append({"hidden":True})
            continue
        c=dict(key=J[row[1]-2],edition=EDITIONS[row[5]],debuff=bool(z[0]),sell_cost=round(z[3]*10),
               eternal=bool(z[15]),rental=bool(z[18]),mult=signed_exp(z[4]),bonus=signed_exp(z[6]),
               x_mult=signed_exp(z[5])+1)
        if row[2]:c["suit"]=SUITS[row[2]-1]
        if row[3]:c["rank"]=R[row[3]-2]
        jokers.append(c)
    catalog={}
    for i in np.flatnonzero(ids[:,0]==11):
        c=face(i)
        if c.get("hidden"):return None
        key=(c.get("suit"),c.get("rank"),c["key"],c["edition"],c["seal"],c["perma_bonus"])
        if key not in catalog:catalog[key]=dict(c,n=0,unplayed=0)
        catalog[key]["unplayed"]+=1;catalog[key]["n"]+=1
    levels={};played={}
    for i in np.flatnonzero(ids[:,0]==10):
        name=H[ids[i,7]];z=val[i]
        if z[5]:
            levels[name]=dict(level=round(z[0]*10),chips=round(signed_exp(z[1])),
                              mult=round(signed_exp(z[2])),played=round(signed_exp(z[3])))
            played[name]=round(z[4]*3)
    return dict(deck=deck,stake=stake,current=B[gi[3]-1],ante=round(f[0]*8),round=round(f[1]*24),
                money=round(f[7]*25),chips=round(signed_exp(f[3])),blind=round(signed_exp(f[2])),
                disabled=bool(f[28]),hands=round(f[5]*5),discards=round(f[6]*5),hand=hand,jokers=jokers,
                draw_n=round(f[18]*52),total_n=round(f[20]*52),joker_limit=round(f[10]*5),hand_limit=round(f[9]*10),
                pchance=float(f[30]*2),base_hands=round(f[37]*4),base_discards=round(f[38]*3),
                levels=levels,played_hands=played,hands_played=round(f[21]*4),discards_used=round(f[22]*4),
                skips=round(f[17]*5),tarot_usage=round(f[44]*10),deck_catalog=list(catalog.values()))
