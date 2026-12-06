"""Compare every legal first hand against independent ordinary simulator transitions."""
from pathlib import Path
import math
import numpy as np

from az_campaign import az, write
from native_hand_preview import visible_scores
from native_visible import B, E, H, J, R
from native_hand_preview import EDITIONS, SEALS, SUITS


def view(g, back, stake):
    d = g.encode(0,False,False,False)
    f=d["glob_f"];ints=d["tok_i"];v=d["tok_f"];gi=d["glob_i"]
    cards=[]
    for j in np.flatnonzero(ints[:,0]==1):
        row=ints[j]
        c=dict(key=E[row[4]],edition=EDITIONS[row[5]],seal=SEALS[row[6]],debuff=bool(v[j,0]))
        if c["key"]!="m_stone":
            c.update(suit=SUITS[row[2]-1],rank=R[row[3]-2])
        cards.append(c)
    jokers=[]
    for j in np.flatnonzero(ints[:,0]==2):
        row=ints[j]
        jokers.append(dict(key=J[row[1]-2],edition=EDITIONS[row[5]],debuff=bool(v[j,0]),
                           sell_cost=round(v[j,3]*10),bonus=round(math.expm1(v[j,6])),
                           mult=round(math.expm1(v[j,4])),x_mult=math.expm1(v[j,5])+1))
    levels={}
    for name,j in zip(H,np.flatnonzero(ints[:,0]==10)):
        if v[j,5]:
            levels[name]=dict(level=round(v[j,0]*10),chips=round(math.expm1(v[j,1])),
                              mult=round(math.expm1(v[j,2])),played=round(math.expm1(v[j,3])))
    return dict(deck=back,stake=stake,current=B[gi[3]-1],ante=g.ante,round=g.round,money=g.dollars,
                chips=g.chips,blind=g.blind_chips,disabled=bool(f[28]),hands=round(f[5]*5),
                discards=round(f[6]*5),hand=cards,jokers=jokers,draw_n=round(f[18]*52),
                total_n=round(f[20]*52),joker_limit=round(f[10]*5),hand_limit=round(f[9]*10),pchance=f[30]*2,
                base_hands=round(f[37]*4),base_discards=round(f[38]*3),levels=levels)


def verify():
    games=checked=0
    sets=[[],["j_joker"],["j_hanging_chad","j_photograph"],["j_blue_joker","j_bull"],
          ["j_shortcut","j_four_fingers"],["j_baseball","j_odd_todd"],["j_juggler","j_blue_joker"],
          ["j_stuntman"],["j_troubadour","j_scary_face"]]
    for deck,stake in [("b_red",2),("b_zodiac",1),("b_checkered",8),("b_plasma",5)]:
        for case,jokers in enumerate(sets):
            g=az.Game(f"VIS{case}TEST",deck,stake,False)
            for j in jokers:
                g.inject(f"inject_joker {J.index(j)} 0 0")
            g.step("select")
            v=view(g,deck,stake)
            masks=[int(a.split()[1]) for a in g.legal_codes() if a.startswith("play ")]
            scores=visible_scores(v,masks)
            assert scores and len(scores)==len(masks)
            for mask,mean,lo,hi,pclear in scores:
                real=g.clone()
                real.step(f"play {mask}")
                expected=real.chips-g.chips
                assert mean==expected==lo==hi,(deck,jokers,mask,expected,mean,v)
                assert pclear==int(expected>=g.blind_chips-g.chips)
            checked+=len(masks)
            games+=1
    result=dict(independent_synthetic_games=games,ordinary_masks_checked=checked,all_equal=True,
                scope="fully visible first hands, deterministic joker effects, four decks")
    path=Path("runs/achievement-decks/visible-preview-check.json")
    write(path,result)
    print(result)


if __name__=="__main__":
    verify()
