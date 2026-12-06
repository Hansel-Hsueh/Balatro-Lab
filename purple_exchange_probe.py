"""Compare complete visible purchases at the same following blind-select position."""
from collections import defaultdict
import hashlib
import numpy as np
import torch
from az_campaign import az,read,sig,write
from purple_branch_fit import OUT,load_games
from purple_public_shop import reconstruct
from purple_shop_search import BINARY,critic

STUDY=OUT/"shop-exchange"
FINGERPRINT="PUBLIC-EXCHANGE-20261204"


@torch.inference_mode()
def values(cases):
    results=[np.full((4,len(moves)),np.nan) for _,_,moves in cases];batch=[];where=[]
    def flush():
        if batch:
            for (i,k,j),v in zip(where,critic().worth(batch)):results[i][k,j]=v
            where.clear();batch.clear()
    for i,(world,tag,moves) in enumerate(cases):
        for k in range(4):
            root=world.clone();root.resample_hidden(f"{FINGERPRINT}-{tag}-{k}")
            for j,sequence in enumerate(moves):
                branch=root.clone()
                for a in sequence:
                    if a not in branch.legal_codes():break
                    branch.step(a)
                else:
                    if branch.phase!="blind_select":continue
                    batch.append(branch.encode(0,False,True,False));where.append((i,k,j))
                    if len(batch)==64:flush()
    flush();return results


def sequence(path,idx):
    cmd=path[idx]
    if cmd=="end_shop":return (cmd,)
    if cmd.startswith(("buy ","redeem ")):return (cmd,"end_shop")
    if cmd.startswith("sell_joker ") and idx+1<len(path) and path[idx+1].startswith("buy "):
        return (cmd,path[idx+1],"end_shop")
    return None


def selections(games):
    chosen={};exchange={}
    for (back,stake,seed),paths in games.items():
        pair=defaultdict(set)
        for a in (z for z in paths if paths[z]):
            for b in (z for z in paths if not paths[z]):
                i=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                if i is None:continue
                pos,neg=sequence(a,i),sequence(b,i)
                if pos and neg and pos!=neg:pair[a[:i]].add((pos,neg))
        for pre,moves in pair.items():
            for a,b in moves:
                if (b,a) in moves:continue
                swap=len(a)==3 or len(b)==3
                key=hashlib.sha256(repr((FINGERPRINT,back,stake,seed,pre,a,b)).encode()).hexdigest()
                item=(key,seed,back,stake,pre,a,b)
                target=exchange if swap else chosen
                if seed not in target or key<target[seed][0]:target[seed]=item
    # Reserve all matched exchanges and fill the remaining fixed panel with ordinary purchases.
    other=[v for s,v in chosen.items() if s not in exchange]
    return sorted([*exchange.values(),*sorted(other)[:max(0,360-len(exchange))]])


def main():
    STUDY.mkdir(exist_ok=True);pf=STUDY/"plan.json"
    data=load_games(read(OUT/"plan.json"));cases=selections(data);del data
    plan=dict(source=sig(__file__),binary=sig(BINARY),cases=[z[0] for z in cases],margin=.04,
              rule="at least 24 high-margin cases, >55% agreement with the eventual winner, and >=50% for exchanges on at least 8")
    if pf.exists():assert read(pf)==plan
    else:write(pf,plan)
    rows=[];torch.set_num_threads(2)
    for off in range(0,len(cases),12):
        f=STUDY/f"batch-{off:03}.json"
        if f.exists():rows+=read(f);continue
        out=[];jobs=[];selected=[]
        for _,seed,back,stake,pre,a,b in cases[off:off+12]:
            g=az.Game(seed,back,stake,False)
            for cmd in pre:g.step(cmd)
            ob=g.encode(0,True,True,False);world=reconstruct(ob,back,stake)
            r=dict(seed=seed,back=back,stake=stake,exchange=(len(a)==3 or len(b)==3));out.append(r)
            if world is None:continue
            tag=f"{back}-{stake}-{round(ob['glob_f'][0]*8)}-{round(ob['glob_f'][1]*24)}"
            jobs.append((world,tag,[a,b]));selected.append(r)
        for r,x in zip(selected,values(jobs)):
            if np.all(np.isfinite(x)):r["margin"]=float((x[:,0]-x[:,1]).mean())
        write(f,out);rows+=out
    high=[r for r in rows if abs(r.get("margin",0))>=plan["margin"]];swaps=[r for r in high if r["exchange"]]
    w=sum(r["margin"]>0 for r in high);sw=sum(r["margin"]>0 for r in swaps)
    result=dict(cases=len(rows),comparable=sum("margin" in r for r in rows),high=len(high),correct=w,swaps=len(swaps),correct_swaps=sw,
                eligible=bool(len(high)>=24 and w>.55*len(high) and len(swaps)>=8 and sw>=.5*len(swaps)),plan=sig(pf))
    write(STUDY/"result.json",result);print(result,flush=True)


if __name__=="__main__":main()
