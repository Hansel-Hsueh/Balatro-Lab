"""Compare legal shop moves using a fixed critic and independent public reconstructions."""
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import torch
from az_campaign import ROOT,WEIGHTS,actioncode,read,sig
from az_look import Look
from antezero_agent.config import Config
from purple_public_shop import reconstruct
from purple_branch_fit import OUT

BINARY=ROOT/".runtime/balatro_purple_shop.pyd"
CHECK=OUT/"critic-pilot/public-validation.json"
RULES=[[2,.045,1],[3,.075,2],[2,.10,1]]


@lru_cache(1)
def critic():
    ck=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    return Look(SimpleNamespace(cfg=Config.from_dict(ck["config"]).model),ck,4)


@torch.inference_mode()
def scores(cases):
    """Cases contain reconstructed public games, a public sampling tag and legal action strings."""
    results=[np.zeros((4,len(moves))) for _,_,moves in cases];batch=[];keys=[]
    def flush():
        if not batch:return
        values=critic().worth(batch)
        for (i,k,j),value in zip(keys,values):results[i][k,j]=value
        keys.clear();batch.clear()
    for i,(root,tag,moves) in enumerate(cases):
        legal=set(root.legal_codes());assert set(moves)<=legal
        for k in range(4):
            shell=root.clone();shell.resample_hidden(f"PURPLE-DISPLAY-{tag}-{k}")
            for j,cmd in enumerate(moves):
                other=shell.clone();other.step(cmd)
                batch.append(other.encode(0,False,True,False));keys.append((i,k,j))
                if len(batch)==64:flush()
    flush()
    return results


def validate(p):
    conf=p["purple_search"]
    assert conf["source"]==sig(__file__) and conf["engine"]==sig(BINARY)
    assert conf["projection"]==sig(ROOT/"purple_public_shop.py") and conf["critic"]==sig(WEIGHTS)
    assert conf["audit"]==sig(CHECK) and read(CHECK)["eligible"]


def alternatives(o,current):
    if current.split()[0] not in ("buy","buy_use","open","sell_joker","reroll","end_shop","redeem"):return []
    offers=[]
    for r in o["ops"][:int(o["n_ops"])]:
        if r[0] not in (8,9,10,11,12,13) or r[2] or r[3] or r[6]>1:continue
        cmd=actioncode(r,0,0)
        rank=float(o["tok_f"][int(r[1]),26]) if r[1]>=0 else 0.
        offers.append((cmd,rank))
    order=[current]
    for cmd in ("end_shop","reroll"):
        if cmd!=current and any(c==cmd for c,_ in offers):order.append(cmd)
    for cmd,_ in sorted(offers,key=lambda q:-q[1]):
        if cmd not in order:order.append(cmd)
        if len(order)==6:break
    return order


class MarketSearch:
    def __init__(self,p):
        validate(p);self.back=p.get("back","b_plasma");self.stake=p["stake"]
        self.start,self.gain,self.limit=p["purple_search"]["rule"]
        self.seen={};self.counts={};self.stats=Counter()

    def clear(self):
        self.seen.clear();self.counts.clear()

    def case(self,i,o,cmd,catalog=None):
        ante=round(float(o["glob_f"][0])*8);rnd=round(float(o["glob_f"][1])*24)
        if ante<self.start or self.seen.get(i)==(ante,rnd):return None
        stamp,n=self.counts.get(i,(None,0))
        if stamp==ante and n>=self.limit:return None
        moves=alternatives(o,cmd)
        if len(moves)<2:return None
        world=reconstruct(o,self.back,self.stake,catalog)
        if world is None:return None
        legal=set(world.legal_codes())
        if cmd not in legal:return None
        moves=[c for c in moves if c in legal]
        if len(moves)<2:return None
        self.seen[i]=(ante,rnd)
        self.stats["shops_scored"]+=1
        return (world,f"{self.back}-{self.stake}-{ante}-{rnd}",moves)

    def pick(self,i,ante,moves,s):
        diff=s-s[:,:1];delta=diff.mean(axis=0)-.6*diff.std(axis=0)/2
        j=int(np.argmax(delta))
        if j and delta[j]>self.gain and (diff[:,j]>0).sum()>=3:
            old,k=self.counts.get(i,(None,0));self.counts[i]=(ante,1+k if old==ante else 1)
            self.stats["changed_actions"]+=1
            return moves[j]
        return moves[0]

    def apply(self,e,active,op,cm,ds):
        jobs=[];ident=[]
        for i in np.flatnonzero(active&(e.glob_i[:,0]==2)&(np.rint(e.glob_f[:,0]*8)>=self.start)):
            ante=round(float(e.glob_f[i,0])*8);rnd=round(float(e.glob_f[i,1])*24)
            if self.seen.get(i)==(ante,rnd):continue
            opts=e.ops[i,:e.n_ops[i]];row=opts[op[i]]
            if row[0] not in (6,8,9,10,11,12,13):continue
            cmd=actioncode(row,cm[i],ds[i]);g=e.game(int(i))
            o=g.encode(0,True,True,False);case=self.case(int(i),o,cmd)
            if case is None:continue
            lookup={actioncode(r,0,0):j for j,r in enumerate(opts) if not r[2] and not r[3] and r[6]<=1}
            ident.append((int(i),ante,cmd,lookup));jobs.append(case)
        for (i,ante,cmd,lookup),(_,_,moves),ss in zip(ident,jobs,scores(jobs)):
            new=self.pick(i,ante,moves,ss)
            if new!=cmd:
                assert new in lookup;op[i],cm[i],ds[i]=lookup[new],0,0

    def native(self,v,cmd,reason):
        if v["state"]!="SHOP":return cmd,reason
        from achievement_native import encode_view
        legal=[a for a in v["legal"] if not a.startswith(("move_joker ","move_hand "))]
        if cmd not in legal:return cmd,reason
        o,_=encode_view(v,legal);case=self.case(0,o,cmd,v.get("deck_catalog"))
        if case is None:return cmd,reason
        new=self.pick(0,v["ante"],case[2],scores([case])[0])
        assert new in legal
        return (new,"public_shop_value") if new!=cmd else (cmd,reason)
