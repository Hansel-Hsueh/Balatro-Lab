"""Train win and sticker-carry decisions at a gold stake already won on this copy.

Only simulated victories receive carry credit. The official in-game inventory
is the sole source of actual sticker counts.
"""
import argparse
import os
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from az_campaign import K, ROOT, SHA, az, read, seeds, sig, write
from achievement_decks import LAB, inventory
from achievement_specialist import play as specialist_play, train as backbone_train
from copy_session import target
from ladder_finetune import deploy
from ladder_store import _table, read as read_bytes
from native_visible import J


def sticker_counts():
    _,copy=target()
    profile=_table(read_bytes(copy/"1/profile.jkr"))
    return {k:int(v.get("wins",{}).get(8,0)) for k,v in profile["joker_usage"].items()}


def replay_carries(rows):
    wins=[]
    for row in rows:
        if not row["win"]:
            continue
        g=az.Game(row["seed"],row["back"],row["stake"],False)
        for action in row["tape"]:g.step(action)
        assert g.is_terminal() and g.run_won and g.chips==row["proof"]["score"]
        # Only terminal audit uses canonical ownership (including unflipped
        # Amber Acorn jokers); this data never reaches a decision.
        public=g.canonical()
        jokers=[val for key,val in public.items()
                if key.startswith("jokers.") and key.endswith(".key") and val in J]
        assert len(jokers)==int(np.sum(g.encode(0,False,False,False)["tok_i"][:,0]==2))
        wins.append(dict(seed=row["seed"],jokers=jokers))
    return wins


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=24)
    a=parser.parse_args()
    back="b_checkered";stake=8
    native=inventory()
    assert native.get(back,{}).get(8,0)>0, "requires an already won gold deck"
    out=ROOT/"runs/gold-collection/checkered-first"
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"inventory-at-start.json").exists():
        earned=sticker_counts()
        write(out/"inventory-at-start.json",dict(back=back,gold_wins=native[back][8],
                                                stamped=sorted(k for k in J if earned.get(k,0)>0),
                                                missing=sorted(k for k in J if not earned.get(k,0))))
    missing=set(read(out/"inventory-at-start.json")["missing"])
    base=dict(back=back,stake=stake,backbone=SHA,engine=sig(az.__file__),w=[0.]*K,
              lowrank="",guard=20,algorithm="gold checkered win-first curriculum",
              parent=SHA,specialist_source=sig(ROOT/"achievement_specialist.py"))
    if not (out/"starting-model.json").exists():write(out/"starting-model.json",base)
    ss=seeds("CHECKERED-GOLD-CARRY-DEV-A",80)
    def assess(label,p):
        path=out/f"{label}-games.json"
        if not path.exists():
            model,cfg=deploy(p)
            rows=specialist_play(model,cfg,p,ss)[0]
            write(path,rows)
        rows=read(path);wins=replay_carries(rows)
        per=[sorted(set(r["jokers"]) & missing) for r in wins]
        result=dict(n=len(rows),wins=len(wins),potential_new_stickers=sum(map(len,per)),
                    distinct_potential_stickers=sorted(set().union(*map(set,per))) if per else [])
        write(out/f"{label}-carried.json",wins)
        write(out/f"{label}-summary.json",result)
        print(label,"gold simulation",len(wins),"/",len(rows),"potential missing joker carries",result["potential_new_stickers"],flush=True)
        return result
    assess("before",base)
    backbone_train(out,base,a.rounds)
    reports={}
    for i in [a.rounds//2,a.rounds]:
        reports[i]=assess(f"round-{i}",read(out/f"candidate{i:02}.json"))
    best=max(reports,key=lambda i:(reports[i]["wins"],reports[i]["potential_new_stickers"]))
    write(out/"choice.json",dict(round=best,primary="win count",tiebreak="previously unstamped jokers at victory",
                                 evaluation_only=True))


if __name__=="__main__":
    main()
