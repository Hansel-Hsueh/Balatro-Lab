"""Compare public native candidate lists against the upstream eight candidate actions."""
import math
import numpy as np
from az_campaign import ROOT, az, sig, write
from native_candidates import training_shortlist
from native_hand_preview import visible_scores
from native_visible import J
from sim_public_view import round_view


def verify():
    stats = dict(decisions=0, old_matching_lists=0, matching_lists=0, matching_features=0,
                 candidates=0, max_abs_error=0.)
    jokers = [[], ["j_blue_joker"], ["j_hanging_chad","j_photograph"], ["j_odd_todd","j_half"],
              ["j_green_joker","j_trousers"], ["j_misprint"], ["j_space"], ["j_bloodstone"]]
    for deck,stake in [("b_plasma",6),("b_blue",6),("b_nebula",4),("b_checkered",8)]:
        for j, owned in enumerate(jokers):
            for seed in range(3):
                g=az.Game(f"LIST{j}{seed}CQ",deck,stake,False)
                for key in owned:
                    g.inject(f"inject_joker {J.index(key)} 0 0")
                g.step("select")
                for step in range(2):
                    if g.phase!="round":break
                    d=g.encode(8,True,False,False)
                    v=round_view(d,deck,stake)
                    observed=[int(s.split()[1]) for s in g.legal_codes() if s.startswith("play ")]
                    rr=training_shortlist(v,set(observed))
                    assert rr
                    top=d["ops"][:int(d["n_ops"]),0]==21
                    ids=[int(k)&0xffffffff for k in d["ops"][:len(top),5][top]]
                    ff=d["ops_f"][:len(top)][top]
                    got=[mask for mask,*_ in rr]
                    old=visible_scores(v,observed)
                    ordered=sorted(old,key=lambda x:(-x[4],-x[1],x[0].bit_count(),x[0]))
                    stats["decisions"]+=1
                    stats["old_matching_lists"]+=int([r[0] for r in ordered[:8]]==ids)
                    stats["matching_lists"]+=int(got==ids)
                    assert got==ids,(deck,owned,seed,step,got,ids)
                    needed=max(1,v["blind"]-v["chips"])
                    feat=np.array([[math.log1p(mean),min(4,mean/needed),clear,math.log1p(low),math.log1p(high),
                                    mask.bit_count()/5,0.] for mask,mean,low,high,clear in rr],dtype=np.float32)
                    delta=float(np.max(np.abs(feat-ff)))
                    stats["max_abs_error"]=max(delta,stats["max_abs_error"])
                    assert delta<2.e-5,(deck,owned,seed,step,delta)
                    stats["matching_features"]+=len(ff)
                    stats["candidates"]+=len(ids)
                    action=f"discard {observed[seed]}" if step==0 else f"play {ids[0]}"
                    assert action in g.legal_codes()
                    g.step(action)
    stats["binary"]=sig(ROOT/".runtime/balatro_candidate_preview.pyd")
    write(ROOT/"runs/achievement-decks/native-candidates-check.json",stats)
    print(stats)


if __name__=="__main__":verify()
