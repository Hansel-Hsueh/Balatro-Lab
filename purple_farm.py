"""Use spare hands to grow a scoring joker when a disjoint, visible winning hand can be retained."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
if __name__=="__main__" and sys.argv[1:2]==["b_plasma"]:sys.path.insert(0,str(ROOT/".runtime/copyfast/python"))
import numpy as np
from az_campaign import actioncode,read,seeds,sig,write
from blue_hand_order import legal_masks
from copy_blue_select import paired
from ladder_store import encode,sha
from native_hand_preview import visible_scores
from native_visible import CENTER
from sim_public_view import round_view

SCALERS={"j_square","j_wee","j_green_joker","j_ride_the_bus","j_hiker","j_supernova","j_trousers"}
VOLATILE={"j_raised_fist","j_blackboard","j_baron","j_mime","j_shoot_the_moon","j_acrobat","j_loyalty_card",
          "j_ice_cream","j_selzer","j_dna","j_dusk","j_obelisk","j_ancient","j_idol","j_vagabond"}
CODES={CENTER[x] for x in SCALERS}
RULES=[[1,6,1.2,1,8],[2,7,1.12,2,14],[1,5,1.35,1,3]]


def validate(p):
    cfg=p["purple_farm"]
    assert cfg["source"]==sig(__file__) and cfg["scorer"]==sig(ROOT/".runtime/balatro_visible_preview.pyd")
    assert len(cfg["rule"])==5


def class_name(cards):
    counts=sorted(Counter(str(c.get("rank")) for c in cards if c.get("key")!="m_stone").values(),reverse=True)
    if not counts:return "High Card"
    if counts[0]==4:return "Four of a Kind"
    if counts[0]==3:return "Three of a Kind"
    if counts[:2]==[2,2]:return "Two Pair"
    return "Pair" if counts[0]==2 else "High Card"


class Hands:
    def __init__(self,p):
        validate(p);self.back=p.get("back","b_plasma");self.stake=p["stake"]
        self.start,self.end,self.margin,self.allowance,self.reserve=p["purple_farm"]["rule"]
        self.used={};self.follow={};self.stats=Counter()

    @staticmethod
    def card_key(c):
        return tuple(c.get(k) for k in ("key","suit","rank","edition","seal","debuff","perma_bonus"))

    def choose(self,i,v,cmd,legal):
        stamp=(v["ante"],v["round"])
        reserved=self.follow.pop(i,None)
        if reserved and reserved[0]==stamp and cmd.startswith(("play ","discard ")):
            required=Counter(reserved[1]);mask=0
            for j,c in enumerate(v["hand"]):
                key=self.card_key(c)
                if not c.get("hidden") and required[key]>0:
                    mask|=1<<j;required[key]-=1
            if not any(required.values()) and mask in legal:
                check=visible_scores(v,[mask],10)
                if check and check[0][2]>=v["blind"]-v["chips"]:
                    cmd=f"play {mask}"
                    self.stats["reserved_finishes"]+=1
        if (not cmd.startswith("play ") or v["current"] not in ("bl_small","bl_big") or v["hands"]<2
                or not self.start<=v["ante"]<=self.end or v["money"]<self.reserve):return cmd
        when=v["ante"],v["round"];old,n=self.used.get(i,(None,0))
        if old!=when:n=0
        if n>=self.allowance:return cmd
        owned={j["key"] for j in v["jokers"] if not j.get("debuff")}
        if not owned&SCALERS or owned&VOLATILE:return cmd
        hand=v["hand"]
        if any(c.get("hidden") or c.get("unknown_face") or c.get("forced") or c.get("key")=="m_steel" for c in hand):return cmd
        remaining=v["blind"]-v["chips"]
        base=int(cmd.split()[1])
        bits=[j for j in range(len(hand)) if base&(1<<j)]
        reserved=[sum(1<<j for j in group) for k in range(1,len(bits)+1) for group in combinations(bits,k)]
        reserved=[m for m in reserved if m in legal]
        first=visible_scores(v,reserved,4) if reserved else None
        if not first:return cmd
        finishers=sorted([r for r in first if r[2]>=remaining*self.margin],key=lambda r:(r[0].bit_count(),-r[2]))
        if not finishers:return cmd
        pick=finishers[0][0];spare=[j for j,c in enumerate(hand) if not pick&(1<<j) and c.get("key")!="m_glass"]
        if not spare:return cmd
        level=v.get("levels") or {};fav=max(level,key=lambda name:level[name].get("played",0),default=None)
        def score(g):
            cards=[hand[j] for j in g];name=class_name(cards);face=any(str(c.get("rank")) in ("King","Queen","Jack") for c in cards)
            return (3*("j_square" in owned and len(g)==4)+4*("j_wee" in owned and any(str(c.get("rank"))=="2" and not c.get("debuff") for c in cards))
                    +2*("j_green_joker" in owned)+2*("j_ride_the_bus" in owned and not face)
                    +("j_hiker" in owned)+2*("j_supernova" in owned and name==fav)+3*("j_trousers" in owned and name=="Two Pair"))
        opts=[]
        for size in range(1,min(4,len(spare))+1):
            for g in combinations(spare,size):
                m=sum(1<<j for j in g);weight=score(g)
                if weight>0 and m in legal:opts.append((weight,m))
        opts.sort(key=lambda z:(-z[0],z[1].bit_count(),z[1]))
        opts=opts[:8]
        if not opts:return cmd
        checked=visible_scores(v,[o[1] for o in opts],6)
        if not checked:return cmd
        good=[(q[0],r[2],r[0]) for q,r in zip(opts,checked) if r[0]==q[1] and r[3]<remaining]
        if not good:return cmd
        _,_,farm=max(good);future=[j for j in range(len(hand)) if not farm&(1<<j)]
        reduced=dict(v,hand=[hand[j] for j in future],hands=v["hands"]-1,hands_played=v.get("hands_played",0)+1)
        shifted=sum(1<<pos for pos,j in enumerate(future) if pick&(1<<j))
        proof=visible_scores(reduced,[shifted],10)
        if not proof or proof[0][2]<remaining*self.margin:return cmd
        self.used[i]=(when,n+1);self.stats["growth_hands"]+=1
        self.follow[i]=(stamp,tuple(self.card_key(hand[j]) for j in range(len(hand)) if pick&(1<<j)))
        return f"play {farm}"

    def apply(self,e,active,op,cm,ds):
        take=active&(e.glob_i[:,0]==1)&(np.rint(e.glob_f[:,5]*5)>=2)&(e.glob_f[:,7]*25>=self.reserve-.01)
        for i in self.follow:
            if i<len(take) and active[i] and e.glob_i[i,0]==1:take[i]=True
        for i in np.flatnonzero(take):
            ops=e.ops[i,:e.n_ops[i]];old=ops[op[i]]
            if old[0] not in (3,4,21):continue
            ids=e.tok_i[i,:e.n_tokens[i]]
            if i not in self.follow and not any(int(row[1]) in CODES for row in ids if row[0]==2):continue
            g=e.game(int(i));v=round_view(g.encode(0,True,False,False),self.back,self.stake)
            if not v:continue
            raw=np.flatnonzero(ops[:,0]==3)
            if len(raw)!=1:continue
            r=ops[raw[0]]
            valid=set(legal_masks(len(v["hand"]),int(r[5])&0xffffffff,int(r[4])&0xffffffff,int(r[2]),int(r[3])))
            cmd=actioncode(old,cm[i],ds[i]);new=self.choose(i,v,cmd,valid)
            if new!=cmd:op[i],cm[i],ds[i]=raw[0],int(new.split()[1]),0

    def native(self,v,cmd,why):
        if v["state"]!="SELECTING_HAND":return cmd,why
        masks={int(k[5:]) for k in v["legal"] if k.startswith("play ")}
        new=self.choose(0,v,cmd,masks)
        assert new in v["legal"]
        return (new,"scaling_with_reserved_play") if cmd!=new else (cmd,why)


def games(p,ss,quick=False):
    a=Hands(p) if "purple_farm" in p else None
    if p.get("back","b_plasma")!="b_plasma":
        from blue_opening import run
        return run(p,ss,a)
    from copy_rescue import Rescue
    from copy_portfolio import PortfolioActor
    from ladder_checked import run
    from ladder_e import Delta
    from ladder_finetune import deploy
    class WithGrowth(PortfolioActor if quick else Rescue):
        def act(self,e,active):
            op,cm,ds,extra=super().act(e,active)
            if a:a.apply(e,active,op,cm,ds)
            return op,cm,ds,extra
    m,c=deploy(p);head=Delta();head.restore(p["delta"]);head.eval()
    kw=dict(p=p,net=head,stats={})
    if not quick:kw["cfg"]=c
    rows,_=run(m,c,ss,p["w"],9 if quick else p["guard"],p["level"],len(ss),False,0,0 if quick else p["look"],
               True,stake=p["stake"],actor_cls=WithGrowth,actor_kw=kw,skip=True)
    return rows,dict(a.stats) if a else {}


def evaluate(p,seeds_in):return games(p,seeds_in)[0]


def train(back,stake):
    from achievement_decks import inventory,check_gate,stage_path
    from achievement_gate import certified
    from blue_opening import anchor
    plasma=back=="b_plasma"
    if max(inventory()[back],default=0)+1!=stake or not plasma and certified(back,stake)[0]>=24:return
    if plasma:
        d=ROOT/"runs/ladder-copy60/stake-6-purple-farm-001"
        ref=ROOT/"runs/ladder-copy60/stake-6-backbone-first/candidate12.json"
    else:
        st=stage_path(back,stake);d=st/"purple-farm-1";ref=anchor(st)
    d.mkdir(exist_ok=True)
    if not (d/"plan.json").exists():
        if ref is None or any(k in read(ref) for k in ("purple_planets","purple_first_tag","purple_farm","blue_opening","blue_draw","blue_trade")):
            write(d/"decision.json",dict(best=0,qualified=False,reason="no compatible reference"));return
        write(d/"plan.json",dict(source=sig(__file__),reference=ref.relative_to(ROOT).as_posix(),hash=sig(ref),rules=RULES,panels=[48,64,80]))
    plan=read(d/"plan.json");ref=ROOT/plan["reference"];assert sig(ref)==plan["hash"] and sig(__file__)==plan["source"]
    parent=read(ref);label=f"PURPLE-FARM-{back}-{stake}";scores=[];trials=[]
    for k,rule in enumerate(plan["rules"],1):
        p=dict(parent,back=back,purple_farm=dict(source=sig(__file__),scorer=sig(ROOT/".runtime/balatro_visible_preview.pyd"),rule=rule))
        if not plasma:p["initial_attempt"]=sha(encode(check_gate(back,stake)[1]))
        write(d/f"candidate{k:02}.json",p);f=d/f"train-{k}.json"
        if not f.exists():
            rows,stats=games(p,seeds(label+"-FIT",48),quick=plasma);write(d/f"stats-{k}.json",stats);write(f,rows)
        scores.append(sum(r["win"]+.006*r["proof"]["before_ante"] for r in read(f)));trials.append(read(d/f"stats-{k}.json").get("growth_hands",0))
    best=int(np.argmax(scores))+1
    if trials[best-1]==0:
        write(d/"decision.json",dict(best=best,qualified=False,reason="no changed training choices"));return
    p=read(d/f"candidate{best:02}.json");held={}
    for label2,n in zip(("A","B"),plan["panels"][1:]):
        ss=seeds(label+"-"+label2,n);b=d/f"baseline-{label2}.json";f=d/f"held-{label2}-{best}.json"
        if not b.exists():write(b,evaluate(parent,ss))
        if not f.exists():write(f,evaluate(p,ss))
        held[label2]=paired(read(f),read(b));write(d/"development.json",held)
        if held[label2]["improved"]<=held[label2]["lost"]:break
    good=len(held)==2 and all(r["improved"]>r["lost"] for r in held.values())
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=held.get("B"),qualified=good))
    if good and not plasma and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,d.name,evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
