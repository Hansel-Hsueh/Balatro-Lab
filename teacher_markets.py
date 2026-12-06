"""Collect visible shop decisions from an independent public Balatro policy."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
import numpy as np
import torch
from az_campaign import ROOT,read,seeds,sig,write
from native_visible import CENTER

WEIGHT=ROOT/".runtime/balatroai-net-SP320M.pt"
WEIGHT_HASH="21eca8a011500dc114d8085c2bfd73d108d9ec9891b042813926e28250f6c1f0"
LAB=ROOT/"runs/achievement-training/teacher-markets"
DECKS=["b_plasma","b_checkered","b_blue","b_ghost","b_painted","b_black","b_magic","b_red",
       "b_green","b_nebula","b_abandoned","b_zodiac","b_yellow","b_anaglyph","b_erratic"]
KINDS=(6,8,9,10,11,12,13)
LIMIT=32


def unlog(value):
    return np.sign(value)*np.expm1(np.abs(value)*np.log(2.))


def catalog_id(key):
    return 1 if key=="c_base" else CENTER.get(key,0)


def compact_ids(ids,size):
    result=np.zeros(size,np.int16)
    result[:min(len(ids),size)]=ids[:size]
    return result


def common_state(ante,round_no,cash,reroll,joker_limit,cons_count,stake,deck,hand_levels):
    return np.asarray([ante/8,round_no/24,np.arcsinh(cash/15),reroll/8,joker_limit/5,cons_count/2,
                       stake/8,float(deck=="b_plasma"),float(deck=="b_checkered"),
                       *(np.log1p(np.clip(hand_levels,0,100))/2)],np.float32)


def item(kind,key,price,edition,eternal,perishable,rental):
    return (kind,key,price/10,float(edition==1),float(edition==2),float(edition==3),
            float(edition==4),float(eternal),float(perishable),float(rental))


class Trace:
    def __init__(self,api,deck,stake,cohort):
        self.api=api;self.deck=deck;self.stake=stake
        self.index={s:i for i,s in enumerate(cohort)}
        self.keys=np.array([catalog_id(k) for k in api.be.catalog_keys()],np.int32)
        self.data=[];self.skipped=Counter()

    def pre(self,vec,arrays,actions,packed,active,cohort,steps):
        o=self.api.P.obs_dict(arrays["obs_f"],arrays["obs_i"])
        g=o["global"]
        selected=np.flatnonzero(active & (g[:,3]>.5))
        if not len(selected):return
        masks=self.api.P.mask_dict(arrays["mask_b"],arrays["mask_i"])
        for i in selected:
            kind=int(actions[i]);ptr=int(packed[i,self.api.IP_PTR])
            if kind not in (4,8,9,10,11,15):
                self.skipped["other_action"]+=1
                continue
            items=[];identity=[]
            def add(atype,idx,newkind,center,price=0.,ed=0,et=0,pe=0,re=0):
                identity.append((atype,idx))
                items.append(item(newkind,center,price,ed,et,pe,re))
            for idx in np.flatnonzero(masks["joker_mask"][i] & bool(masks["action_type_mask"][i,4])):
                j=o["jokers"][i,idx]
                add(4,int(idx),6,self.keys[o["jokers_id"][i,idx]],unlog(j[2]),int(j[3]),*j[4:7])
            cards=o["shop"][i];ids=self.keys[o["shop_id"][i]]
            for atype,mask in ((8,"shop_mask"),(9,"shop_buy_and_use_mask"),(11,"pack_open_mask")):
                if not masks["action_type_mask"][i,atype]:continue
                for idx in np.flatnonzero(masks[mask][i]):
                    slot=7+int(idx) if atype==11 else int(idx)
                    if slot>=len(cards):continue
                    card=cards[slot]
                    if not card[0]:continue
                    actual=11 if atype==11 else 9 if atype==9 else 10 if card[4] else 8
                    add(atype,int(idx),actual,ids[slot],unlog(card[6]),int(card[7]),*o["shop_x"][i,slot,:3])
            for atype,code in ((10,12),(15,13)):
                if masks["action_type_mask"][i,atype]:add(atype,-1,code,0)
            label=(kind,ptr if kind not in (10,15) else -1)
            if label not in identity:
                self.skipped["extended_or_unmapped"]+=1
                continue
            if not 2<=len(items)<=LIMIT:continue
            mask=np.array([float(g[i,57+6*j]) for j in range(12)])
            state=common_state(round(g[i,17]*8),round(unlog(g[i,19])),round(unlog(g[i,21])),
                               round(unlog(g[i,37])),round(g[i,30]*10),round(g[i,34]*4),
                               self.stake,self.deck,np.rint(unlog(mask)))
            held=compact_ids(self.keys[o["jokers_id"][i]],10)
            cons=compact_ids(self.keys[o["consumables_id"][i]],4)
            stock=compact_ids(ids,9)
            observ=np.zeros((LIMIT,10),np.float16);observ[:len(items)]=items
            self.data.append((self.index[cohort[i]],state,held,cons,stock,observ,identity.index(label),len(items)))

    def post(self,arrays,active):pass


def main():
    q=argparse.ArgumentParser();q.add_argument("--parts",type=int,default=32);q.add_argument("--batch",type=int,default=64)
    a=q.parse_args()
    sys.path[:0]=[str(ROOT/".runtime/forkei-python"),str(ROOT/".runtime/forkei-teacher/engine-py/python")]
    import evalkit
    assert sig(WEIGHT)==WEIGHT_HASH
    d=LAB;d.mkdir(parents=True,exist_ok=True)
    plan=dict(source=sig(__file__),weight=WEIGHT_HASH,parts=a.parts,batch=a.batch,
              commit="227a83b75a53a277c4aeac2636b6c3f3a01fe823",binding=sig(ROOT/".runtime/forkei-python/balatro_env.pyd"),
              optimizer_target="teacher decisions made in ordinary shops using only player-visible features")
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    torch.set_num_threads(4)
    policy=evalkit.load_policy(str(WEIGHT),torch.device("cpu"))
    cases=[("b_plasma",6),("b_checkered",8),("b_blue",6),("b_ghost",5),
           ("b_plasma",6),("b_checkered",8),("b_painted",3),("b_red",6),
           ("b_plasma",6),("b_checkered",8),("b_black",3),("b_magic",5),
           ("b_green",6),("b_nebula",5),("b_zodiac",6),("b_yellow",6)]
    for k in range(a.parts):
        fp=d/f"shops{k+1:03}.npz";receipt=d/f"games{k+1:03}.json"
        if fp.exists() and receipt.exists():continue
        deck,stake=cases[k%len(cases)];ss=seeds("SP320M-SHOP-DEMONSTRATIONS-DEC03",a.batch,k*a.batch)
        trace=Trace(evalkit,deck,stake,ss)
        rows,_=evalkit.run_panel(policy,ss,device=torch.device("cpu"),stake=stake,deck=deck,
                unlock="full",threads=4,chunk=min(64,a.batch),amp_dtype=None,trace=trace)
        assert len(rows)==len(ss) and {r["seed"] for r in rows}==set(ss) and all(not r["truncated"] for r in rows)
        assert trace.data and trace.skipped["extended_or_unmapped"]<.05*len(trace.data)
        arrays=zip(*trace.data)
        game_ids,ctx,held,cons,stock,items,label,nchoices=(np.asarray(values) for values in arrays)
        tmp=fp.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,game=(game_ids+k*a.batch).astype(np.int32),ctx=ctx,held=held,cons=cons,
                            stock=stock,items=items,label=label.astype(np.uint8),nchoices=nchoices.astype(np.uint8))
        tmp.replace(fp);write(receipt,dict(deck=deck,stake=stake,seeds=ss,wins=sum(r["won"] for r in rows),
                                          decisions=len(trace.data),skipped=dict(trace.skipped),outcomes=rows))
        print("Teacher demonstrations",k+1,deck,stake,len(rows),len(trace.data),flush=True)


if __name__=="__main__":main()
