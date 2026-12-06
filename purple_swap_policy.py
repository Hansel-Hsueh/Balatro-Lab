"""Compare visible end-shop lineups, including selling a joker to buy a specific displayed replacement."""
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["b_plasma"]:sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import ROOT,WEIGHTS,actioncode,read,seeds,sig,write
from blue_lineup_trade import NEVER
from copy_blue_select import paired
from ladder_store import encode,sha
from native_visible import CENTER
from purple_exchange_probe import STUDY,values
from purple_public_shop import reconstruct
from purple_shop_search import BINARY

RULES=[[2,.04,1],[3,.065,2],[1,.10,1]]
SAFE={CENTER[k] for k in NEVER}


def configuration(rule):
    result=STUDY/"result.json";assert read(result)["eligible"]
    return dict(source=sig(__file__),scoring=sig(ROOT/"purple_exchange_probe.py"),projection=sig(ROOT/"purple_public_shop.py"),
                engine=sig(BINARY),critic=sig(WEIGHTS),pilot=sig(result),rule=rule)


def validate(p):assert p["purple_swap"]==configuration(p["purple_swap"]["rule"])


class Exchanges:
    def __init__(self,p):
        validate(p);self.back=p.get("back","b_plasma");self.stake=p["stake"]
        self.start,self.margin,self.cap=p["purple_swap"]["rule"]
        self.seen={};self.count={};self.waiting={};self.stats=Counter()

    def clear(self):
        self.seen.clear();self.count.clear();self.waiting.clear()

    def prepare(self,i,o,cmd,legal,catalog=None):
        ante=round(float(o["glob_f"][0])*8);rnd=round(float(o["glob_f"][1])*24);when=(ante,rnd)
        nt=int(o["n_tokens"]);ids=o["tok_i"][:nt];f=o["tok_f"][:nt]
        kept=np.flatnonzero(ids[:,0]==2);goods=np.flatnonzero(ids[:,0]==4)
        held=tuple((int(ids[t,1]),int(ids[t,5])) for t in kept)
        pending=self.waiting.pop(i,None)
        if pending:
            stamp,slot,name,edition,desired=pending;buy=f"buy {slot}"
            if stamp==when and held==desired and slot<len(goods) and buy in legal:
                offer=ids[goods[slot]]
                if (offer[1],offer[5])==(name,edition):
                    self.stats["completed_exchanges"]+=1
                    return buy,None
        if cmd!="end_shop" or ante<self.start or self.seen.get(i)==when:return None,None
        old,total=self.count.get(i,(None,0))
        if old==ante and total>=self.cap:return None,None
        options=[(("end_shop",),None)];ranked=[]
        cash=float(o["glob_f"][7])*25;bank=float(o["glob_f"][31])*20
        for slot,t in enumerate(goods):
            key=int(ids[t,1]);cost=round(float(f[t,2])*10)
            if not 2<=key<152:continue
            buy=f"buy {slot}";edition=int(ids[t,5]);value=float(f[t,26])
            if buy in legal:
                ranked.append((value-.015*cost,(buy,"end_shop"),None));continue
            for h,owned in enumerate(kept):
                sell=f"sell_joker {h}"
                if (sell not in legal or int(ids[owned,1]) in SAFE or ids[owned,5]==4 or f[owned,15] or
                        cash+round(float(f[owned,3])*10)-cost<bank-.001):continue
                rest=held[:h]+held[h+1:]
                ranked.append((value+float(f[owned,26])-.015*cost,(sell,buy,"end_shop"),(when,slot,key,edition,rest)))
        for _,moves,after in sorted(ranked,key=lambda x:-x[0])[:12]:options.append((moves,after))
        if len(options)==1:return None,None
        world=reconstruct(o,self.back,self.stake,catalog)
        if world is None:return None,None
        self.seen[i]=when;self.stats["shops_compared"]+=1
        return None,((world,f"{self.back}-{self.stake}-{ante}-{rnd}",[seq for seq,_ in options]),options,ante)

    def pick(self,i,job,result):
        _,options,ante=job
        if not np.isfinite(result[:,0]).all():return None
        delta=result-result[:,:1];quality=np.full(len(options),-np.inf)
        ok=np.all(np.isfinite(delta),axis=0)
        quality[ok]=delta[:,ok].mean(0)-.6*delta[:,ok].std(0)/2
        j=int(np.argmax(quality))
        if j==0 or quality[j]<=self.margin or (delta[:,j]>0).sum()<3:return None
        old,n=self.count.get(i,(None,0));self.count[i]=(ante,n+1 if old==ante else 1)
        moves,after=options[j]
        if after:self.waiting[i]=after;self.stats["planned_exchanges"]+=1
        else:self.stats["direct_buys"]+=1
        return moves[0]

    def apply(self,e,active,op,cm,ds):
        jobs=[];details=[]
        for i in np.flatnonzero(active&(e.glob_i[:,0]==2)):
            opts=e.ops[i,:e.n_ops[i]];row=opts[op[i]]
            if row[0]!=13 and i not in self.waiting:continue
            ante=round(float(e.glob_f[i,0])*8);rnd=round(float(e.glob_f[i,1])*24)
            if i not in self.waiting and (ante<self.start or self.seen.get(i)==(ante,rnd)):continue
            cmd=actioncode(row,cm[i],ds[i]);lookup={actioncode(r,0,0):j for j,r in enumerate(opts) if r[0] in (6,8,13)}
            view=e.game(int(i)).encode(0,True,True,False)
            now,job=self.prepare(int(i),view,cmd,lookup)
            if now:op[i],cm[i],ds[i]=lookup[now],0,0
            elif job is not None:jobs.append(job);details.append((i,lookup))
        for job,(i,lookup),res in zip(jobs,details,values([x[0] for x in jobs])):
            action=self.pick(int(i),job,res)
            if action is not None:op[i],cm[i],ds[i]=lookup[action],0,0

    def native(self,v,cmd,why):
        if v["state"]!="SHOP":return cmd,why
        if cmd!="end_shop" and 0 not in self.waiting:return cmd,why
        from achievement_native import encode_view
        legal=[x for x in v["legal"] if not x.startswith(("move_joker ","move_hand "))]
        o,_=encode_view(v,legal);now,job=self.prepare(0,o,cmd,legal,v.get("deck_catalog"))
        action=now if now else self.pick(0,job,values([job[0]])[0]) if job else None
        if action is None:return cmd,why
        assert action in legal
        return action,"public_end_shop_exchange"


def games(p,ss,quick=False):
    guide=Exchanges(p) if "purple_swap" in p else None
    if p.get("back","b_plasma")!="b_plasma":
        from blue_opening import run
        return run(p,ss,guide)
    from copy_portfolio import PortfolioActor
    from copy_rescue import Rescue
    from ladder_checked import run
    from ladder_e import Delta
    from ladder_finetune import deploy
    class Buyer(PortfolioActor if quick else Rescue):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            if guide:guide.apply(e,active,op,cm,ds)
            return op,cm,ds,extra
    m,c=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    args=dict(p=p,net=head,stats={})
    if not quick:args["cfg"]=c
    rows,_=run(m,c,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],True,
               stake=p["stake"],actor_cls=Buyer,actor_kw=args,skip=True)
    return rows,dict(guide.stats) if guide else {}


def evaluate(p,ss):return games(p,ss)[0]


def train(back,stake):
    from achievement_decks import stage_path,inventory,check_gate
    from achievement_gate import certified
    from blue_opening import anchor
    from blue_recovery import reference
    from purple_league import donor_pool,EXTERNAL,actual
    if max(inventory()[back],default=0)+1!=stake:return
    plasma=back=="b_plasma"
    if plasma:
        d=ROOT/"runs/ladder-copy60/stake-6-purple-swap-001"
        src=ref=ROOT/"runs/ladder-copy60/stake-6-backbone-first/candidate12.json"
    else:
        if certified(back,stake)[0]>=24:return
        st=stage_path(back,stake);d=st/"purple-swap-1";_,base=check_gate(back,stake);src=anchor(st);ref=reference(st)
        if src is None or any(read(src).get(k) for k in (*EXTERNAL,"purple_search","purple_swap")):src=donor_pool(back,stake)[0]
    d.mkdir(exist_ok=True);pf=d/"plan.json"
    if not pf.exists():write(pf,dict(source=sig(__file__),base=src.relative_to(ROOT).as_posix(),base_hash=sig(src),
        reference=ref.relative_to(ROOT).as_posix(),ref_hash=sig(ref),study=sig(STUDY/"result.json"),panels=[32,64,80],rules=RULES))
    plan=read(pf);src,ref=ROOT/plan["base"],ROOT/plan["reference"]
    assert sig(src)==plan["base_hash"] and sig(ref)==plan["ref_hash"] and sig(__file__)==plan["source"]
    parent=dict(read(src),back=back,stake=stake)
    if not plasma:parent.update(source=base["source"],engine=base["engine"],parent=base["parent"],initial_attempt=sha(encode(base)))
    tag=f"PUBLIC-END-LINEUP-{back}-{stake}";ranking=[]
    for j,rule in enumerate(plan["rules"],1):
        p=dict(parent,purple_swap=configuration(rule));cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        fp=d/f"train-{j}.json"
        if not fp.exists():
            rows,stat=games(p,seeds(tag+"-FIT",32),quick=plasma);write(d/f"stats-{j}.json",stat);write(fp,rows)
        ranking.append(sum(r["win"]+.005*r["proof"]["before_ante"] for r in read(fp)))
    j=int(np.argmax(ranking))+1;p=read(d/f"candidate{j:02}.json")
    stat=read(d/f"stats-{j}.json");held={}
    if not stat.get("direct_buys",0)+stat.get("completed_exchanges",0):
        write(d/"decision.json",dict(best=j,qualified=False,first={},confirm=None,reason="no completed training purchases"));return
    for label,n in zip(("A","B"),plan["panels"][1:]):
        ss=seeds(tag+"-"+label,n);f=d/f"baseline-{label}.json";q=d/f"held-{label}-{j}.json"
        if not f.exists():
            original=read(ref)
            if plasma:rows=evaluate(original,ss)
            elif "purple_search" in original:
                from purple_public_policy import evaluate as search
                rows=search(original,ss)
            else:rows=actual(original,ss)
            write(f,rows)
        if not q.exists():
            rows,stat=games(p,ss);write(d/f"stats-{label}.json",stat);write(q,rows)
        held[label]=paired(read(q),read(f));write(d/"development.json",held)
        if held[label]["improved"]<=held[label]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=j,qualified=good,first={str(j):held["A"]},confirm=held.get("B")))
    if good and not plasma and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
