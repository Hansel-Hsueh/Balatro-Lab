"""Translate the same public observation into an isolated shop for training and native play."""
from pathlib import Path
import sys
import numpy as np
from az_campaign import ROOT
from native_hand_preview import EDITIONS,R,SEALS,SUITS,arguments
from native_market_preview import front
from native_visible import B,CENTER,E,H,T,V
from sim_public_view import round_view,signed_exp

sys.path.insert(0,str(ROOT/".runtime"))
from balatro_purple_shop import public_shop

INV={v:k for k,v in CENTER.items()}
STATUS=("Select","Upcoming","Current","Defeated","Skipped")


def reconstruct(o,back,stake,catalog=None):
    if int(o["glob_i"][0])!=2:return None
    nt=int(o["n_tokens"]);ids=o["tok_i"][:nt];tf=o["tok_f"][:nt];f=o["glob_f"];gi=o["glob_i"]
    if (ids[:,0]==8).any() or np.any(tf[:,16]>.5):return None
    v=round_view(o,back,stake)
    if not v or any(j.get("hidden") for j in v["jokers"]):return None
    source=catalog if catalog is not None else v["deck_catalog"]
    if not source or any(c.get("hidden") or c.get("key") not in E for c in source):return None
    pool=sorted(tuple(front(c)) for c in source for _ in range(int(c["n"])))
    if len(pool)!=v["total_n"] or not pool:return None
    blinds=np.flatnonzero(ids[:,0]==9)
    if len(blinds)!=3:return None
    boss=INV.get(int(ids[blinds[-1],1]));states=[];labels=[]
    if boss not in B:return None
    for z in blinds:
        status=[name for j,name in enumerate(STATUS) if tf[z,2+j]>.5]
        if len(status)!=1:return None
        states.append(status[0])
    for j in (5,6):
        tag=int(gi[j]);labels.append(T[tag-1] if 0<tag<=len(T) else "")
    v.update(hand=[source[0]],current=boss,blind=round(signed_exp(tf[blinds[-1],0])),draw_n=len(pool)-1,
             disabled=False,chips=0)
    for joker,z in zip(v["jokers"],np.flatnonzero(ids[:,0]==2)):
        y=tf[z]
        if y[10]:joker["extra"]=float(y[10])*10
        if y[13]:joker["caino_xmult"]=signed_exp(y[13])
        if y[14]:joker["loyalty_remaining"]=float(y[14])*5
    args=arguments(v)
    if not args:return None
    _,_,_,numbers,_,jokers,hands=args;items=[]
    for zone in (3,4,5,6):
        for i in np.flatnonzero(ids[:,0]==zone):
            row=ids[i];val=tf[i];key=INV.get(int(row[1]));face=[0.]*6
            if int(row[1])==1:
                key=E[int(row[4])]
                if key!="m_stone" and (row[2]<1 or row[3]<2):return None
                face=[max(0,int(row[2])-1),max(0,int(row[3])-2),int(row[4]),int(row[5]),int(row[6]),round(signed_exp(val[9]))]
            if not key:return None
            items.append((zone,key,[round(float(val[2])*10),int(row[5]),bool(val[15]),bool(val[18]),*face]))
    counters=[float(f[31])*20,float(f[36]),float(f[16])*25,float(f[41])*2,round(float(f[14])*5),
              round(float(f[15])),round(float(f[32])*50),round(float(f[34])*20),round(float(f[35])*50),
              round(float(f[39])*3),bool(f[42]),round(float(f[45])*10),round(float(f[46])*5),
              round(float(f[12])*2),round(signed_exp(f[2])),round(signed_exp(f[3]))]
    last=[B[int(gi[3])-1] if gi[3] else "",H[int(gi[7])-1] if gi[7] else "",INV.get(int(gi[8]),"")]
    used=[k for j,k in enumerate(V) if f[48+j]>.5]
    try:return public_shop(back,stake,boss,numbers,jokers,hands,pool,states,labels,used,items,counters,last)
    except ValueError:return None
