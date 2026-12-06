"""Train and evaluate the public shop critic on complete ordinary and Plasma games."""
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["b_plasma"]:sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import ROOT,WEIGHTS,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha
from purple_shop_replication import DEST
from purple_shop_search import BINARY,CHECK,MarketSearch,RULES


def configuration(rule):
    final=read(DEST)
    assert final["eligible"] and final["original"]==sig(CHECK)
    return dict(engine=sig(BINARY),projection=sig(ROOT/"purple_public_shop.py"),source=sig(ROOT/"purple_shop_search.py"),
                calibration=sig(__file__),critic=sig(WEIGHTS),audit=sig(DEST),rule=rule)


def validate(p):
    conf=p["purple_search"]
    assert conf==configuration(conf["rule"]) and len(conf["rule"])==3


class ConfirmedSearch(MarketSearch):
    def __init__(self,p):
        validate(p);self.back=p.get("back","b_plasma");self.stake=p["stake"]
        self.start,self.gain,self.limit=p["purple_search"]["rule"]
        self.seen={};self.counts={};self.stats=Counter()

    def native(self,v,cmd,reason):
        if v["state"]!="SHOP":return cmd,reason
        from achievement_native import encode_view
        from purple_shop_search import scores
        legal=[k for k in v["legal"] if not k.startswith(("move_joker ","move_hand "))]
        if cmd not in legal:return cmd,reason
        ob,_=encode_view(v,legal)
        case=self.case(0,ob,cmd,v.get("deck_catalog"))
        if case is None:return cmd,reason
        world,tag,possible=case;moves=[k for k in possible if k in legal]
        if len(moves)<2:return cmd,reason
        chosen=self.pick(0,v["ante"],moves,scores([(world,tag,moves)])[0])
        return (chosen,"public_shop_value") if chosen!=cmd else (cmd,reason)


def games(p,ss,quick=False):
    a=ConfirmedSearch(p) if "purple_search" in p else None
    if p.get("back","b_plasma")!="b_plasma":
        from blue_opening import run
        return run(p,ss,a)
    from copy_rescue import Rescue
    from copy_portfolio import PortfolioActor
    from ladder_checked import run
    from ladder_e import Delta
    from ladder_finetune import deploy
    class PublicShopper(PortfolioActor if quick else Rescue):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            if a:a.apply(e,active,op,cm,ds)
            return op,cm,ds,extra
    m,c=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=c
    rows,_=run(m,c,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],
               True,stake=p["stake"],actor_cls=PublicShopper,actor_kw=kw,skip=True)
    return rows,dict(a.stats) if a else {}


def evaluate(p,ss):return games(p,ss)[0]


def train(back,stake):
    from achievement_decks import inventory,check_gate,stage_path
    from achievement_gate import certified
    from blue_opening import anchor
    from blue_recovery import reference
    from purple_league import actual,donor_pool,EXTERNAL
    if max(inventory()[back],default=0)+1!=stake:return
    plasma=back=="b_plasma"
    if plasma:
        d=ROOT/"runs/ladder-copy60/stake-6-purple-search-001"
        basefile=ROOT/"runs/ladder-copy60/stake-6-backbone-first/candidate12.json";reffile=basefile
    else:
        if certified(back,stake)[0]>=24:return
        st=stage_path(back,stake);d=st/"purple-search-1";_,initial=check_gate(back,stake)
        basefile=anchor(st);reffile=reference(st)
        if basefile is None or any(read(basefile).get(k) for k in (*EXTERNAL,"purple_search")):
            basefile=donor_pool(back,stake)[0]
    d.mkdir(exist_ok=True);pf=d/"plan.json"
    if not pf.exists():
        write(pf,dict(source=sig(__file__),base=basefile.relative_to(ROOT).as_posix(),base_hash=sig(basefile),
                  reference=reffile.relative_to(ROOT).as_posix(),ref_hash=sig(reffile),audit=sig(DEST),rules=RULES,panels=[32,64,80]))
    plan=read(pf);basefile=ROOT/plan["base"];reffile=ROOT/plan["reference"]
    assert plan["source"]==sig(__file__) and plan["audit"]==sig(DEST) and sig(basefile)==plan["base_hash"] and sig(reffile)==plan["ref_hash"]
    parent=dict(read(basefile),back=back,stake=stake);tag=f"PUBLIC-SHOP-PURPLE-{back}-{stake}"
    if not plasma:parent.update(source=initial["source"],engine=initial["engine"],parent=initial["parent"],initial_attempt=sha(encode(initial)))
    scores=[]
    for k,rule in enumerate(plan["rules"],1):
        p=dict(parent,purple_search=configuration(rule));fp=d/f"candidate{k:02}.json"
        if fp.exists():assert read(fp)==p
        else:write(fp,p)
        f=d/f"train-{k}.json"
        if not f.exists():
            rows,stats=games(p,seeds(tag+"-FIT",32),quick=plasma)
            write(d/f"stats-{k}.json",stats);write(f,rows)
        scores.append(sum(r["win"]+.006*r["proof"]["before_ante"] for r in read(f)))
    best=int(np.argmax(scores))+1
    if read(d/f"stats-{best}.json").get("changed_actions",0)==0:
        write(d/"decision.json",dict(best=best,first={},confirm=None,qualified=False,reason="no changed training games"));return
    p=read(d/f"candidate{best:02}.json");held={}
    for label,n in zip(("A","B"),plan["panels"][1:]):
        panel=seeds(tag+"-"+label,n);ref=d/f"baseline-{label}.json";f=d/f"held-{label}-{best}.json"
        if not ref.exists():write(ref,evaluate(read(reffile),panel) if plasma else actual(read(reffile),panel))
        if not f.exists():
            rows,stats=games(p,panel);write(d/f"stats-{label}.json",stats);write(f,rows)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print(back,stake,label,held[label],flush=True)
        if held[label]["improved"]<=held[label]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=held.get("B"),qualified=good))
    if good and not plasma and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
