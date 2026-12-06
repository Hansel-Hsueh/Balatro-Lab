"""Reconstruct native-shaped public markets, then compare their model inputs with the simulator."""
import math
from pathlib import Path
import numpy as np
from az_campaign import az,write
from sim_public_view import round_view,signed_exp
from native_hand_preview import EDITIONS,SEALS,SUITS
from native_visible import CENTER,J,V,E,R
from native_market_preview import apply_market


def shop_view(g,deck,stake):
    d=g.encode(0,True,False,False)
    v=round_view(d,deck,stake);v["state"]="SHOP"
    inverse={i:k for k,i in CENTER.items()}
    ids=d["tok_i"];vf=d["tok_f"]
    blinds=[]
    for ix in np.flatnonzero(ids[:,0]==9):
        status=next((s for j,s in enumerate(("Select","Upcoming","Current","Defeated","Skipped")) if vf[ix,j+2]),"Upcoming")
        blinds.append(dict(key=inverse[ids[ix,1]],status=status,target=round(math.expm1(vf[ix,0]))))
    v["blinds"]=blinds;v["used"]={k:True for i,k in enumerate(V) if d["glob_f"][48+i]}
    for z,label in [(3,"consumables"),(4,"shop"),(5,"vouchers"),(7,"pack")]:
        cards=[]
        for ix in np.flatnonzero(ids[:,0]==z):
            r=ids[ix];f=vf[ix]
            if r[1]==1:
                c=dict(key=E[r[4]],seal=SEALS[r[6]],perma_bonus=round(signed_exp(f[9])))
                if c["key"]!="m_stone":c.update(suit=SUITS[r[2]-1],rank=R[r[3]-2])
            else:c=dict(key=inverse[r[1]])
            c.update(cost=round(f[2]*10),edition=EDITIONS[r[5]],eternal=bool(f[15]),rental=bool(f[18]))
            cards.append(c)
        v[label]=cards
    return v,d


def verify():
    errors=[];item_errors=[];states=0;total_items=0
    for deck,stake in [("b_red",4),("b_plasma",6),("b_checkered",8)]:
        for number in range(13):
            g=az.Game(f"MARK{number:02}TH",deck,stake,False)
            if number%3:g.inject(f"inject_joker {J.index('j_bull')} 0 0")
            if number%2:g.inject(f"inject_joker {J.index('j_photograph')} 0 0")
            g.inject("inject_dollars 35")
            g.step("select")
            for _ in range(30):
                if g.phase=="round_eval":
                    g.step("cash_out");break
                if g.phase!="round":break
                d=g.encode(5,False,False,False)
                g.step(f"play {int(d['ops'][0,5])&0xffffffff}")
            if g.phase!="shop":continue
            v,d=shop_view(g,deck,stake);reference=g.encode(0,True,True,False)
            assert apply_market(v,d)
            errors.append(np.abs(d["glob_f"][155:161]-reference["glob_f"][155:161]))
            n=int(d["n_tokens"]);targets=np.isin(d["tok_i"][:n,0],[2,3,4,5,7])
            x=d["tok_f"][:n][targets,26:30];y=reference["tok_f"][:n][targets,26:30]
            assert np.array_equal(x[:,3],y[:,3]),(x,y)
            ids=(x[:,3]==1)
            if ids.any():item_errors.extend(np.abs(x[ids,:3]-y[ids,:3]).tolist())
            total_items+=int(ids.sum());states+=1
    stats=dict(markets=states,marked_items=total_items,
               capacity_mean_abs_error=np.mean(errors,0).tolist(),
               identical_capacity_fraction=float(np.mean(np.max(errors,1)<1.e-4)),
               item_mean_abs_error=np.mean(item_errors,0).tolist())
    assert states>=24 and np.isfinite(np.array(errors)).all()
    write(Path("runs/achievement-decks/native-market-check.json"),stats);print(stats)


if __name__=="__main__":verify()
