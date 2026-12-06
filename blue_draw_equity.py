"""Compare legal discards on common, independently sampled public deck compositions."""
from collections import Counter
import sys
import numpy as np
from achievement_decks import inventory,stage_path,check_gate
from achievement_gate import certified
from az_campaign import ROOT,actioncode,read,seeds,sig,write
from blue_hand_order import legal_masks
from blue_opening import Opening,anchor,run
from copy_blue_select import paired
from ladder_store import encode,sha
from native_candidates import training_shortlist
from native_hand_preview import arguments,visible_scores
from native_market_preview import front
from sim_public_view import round_view
sys.path.insert(0,str(ROOT/".runtime"))
from balatro_blue_draw import choose_draw

SETTINGS=[(1,1,3),(2,2,3),(4,3,4)]


def validate(p):
    cfg=p["blue_draw"];assert cfg["source"]==sig(__file__) and cfg["calculator"]==sig(ROOT/".runtime/balatro_blue_draw.pyd")
    assert cfg["view"]==sig(ROOT/"sim_public_view.py") and cfg["cards"]==sig(ROOT/"native_hand_preview.py")


class Draw:
    def __init__(self,p):
        validate(p);self.back=p["back"];self.stake=p["stake"];self.knobs=p["blue_draw"]["settings"]
        self.seen={};self.stats=Counter()
        self.shopping=Opening(p) if "blue_opening" in p else None

    def choose(self,i,v,action,plays,discards):
        ante_limit,hands_limit,budget=self.knobs
        if not action.startswith(("play ","discard ")) or v["ante"]<ante_limit or v["hands"]>hands_limit or v["discards"]<1:return action
        if v["current"] in ("bl_hook","bl_pillar","bl_amber_acorn") or not v.get("deck_catalog") or not 1<=len(discards)<=1600 or not 1<=len(plays)<=1600:return action
        # One visit per hand count keeps a later last-hand decision eligible.
        stamp=(v["ante"],v["round"],v["hands"])
        if self.seen.get(i)==stamp:return action
        args=arguments(v)
        if args is None:return action
        top=training_shortlist(v,set(plays))
        if not top:return action
        score=visible_scores(v,[top[0][0]],4)
        if not score:return action
        needed=max(1,v["blind"]-v["chips"])
        if score[0][2]>=needed or score[0][1]*v["hands"]>=1.45*needed:return action
        pool=[]
        for c in v["deck_catalog"]:
            if c["unplayed"]:pool.extend([front(c)]*c["unplayed"])
        if len(pool)!=v["draw_n"] or not pool:return action
        self.seen[i]=stamp;word,mask=action.split();start=(word=="discard",int(mask))
        drop,value=choose_draw(*args,sorted(pool),start,plays,discards,budget)
        new=f"{'discard' if drop else 'play'} {value}"
        self.stats["searched"]+=1
        if new!=action:self.stats["changed"]+=1
        return new

    def apply(self,e,active,op,cm,ds):
        if self.shopping:self.shopping.apply(e,active,op,cm,ds)
        a,h,_=self.knobs
        idx=np.flatnonzero(active&(e.glob_i[:,0]==1)&(np.rint(e.glob_f[:,0]*8)>=a)&(np.rint(e.glob_f[:,5]*5)<=h)&(e.glob_f[:,6]>0))
        for i in idx:
            ops=e.ops[i,:e.n_ops[i]];row=ops[op[i]]
            if row[0] not in (3,4,21):continue
            legal={}
            for kind in (3,4):
                matches=np.flatnonzero(ops[:,0]==kind)
                if len(matches)==1:
                    k=int(matches[0]);s=ops[k];n=int(e.n_hand[i])
                    legal[kind]=k,legal_masks(n,int(s[5])&0xffffffff,int(s[4])&0xffffffff,int(s[2]),int(s[3]))
            if len(legal)!=2:continue
            stamp=(round(e.glob_f[i,0]*8),round(e.glob_f[i,1]*24),round(e.glob_f[i,5]*5))
            if self.seen.get(i)==stamp:continue
            g=e.game(int(i));v=round_view(g.encode(0,True,False,False),self.back,self.stake)
            if not v:continue
            cmd=actioncode(row,cm[i],ds[i])
            move=self.choose(i,v,cmd,legal[3][1],legal[4][1])
            if move!=cmd:
                kind,mask=move.split();op[i],cm[i],ds[i]=legal[3 if kind=="play" else 4][0],int(mask),0

    def native(self,v,action,reason):
        if v["state"]!="SELECTING_HAND":return action,reason
        plays=sorted(int(c[5:]) for c in v["legal"] if c.startswith("play "))
        discards=sorted(int(c[8:]) for c in v["legal"] if c.startswith("discard "))
        new=self.choose(0,v,action,plays,discards)
        assert new in v["legal"]
        return (new,"paired_draw_equity") if new!=action else (action,reason)


def evaluate(p,ss):
    adviser=Draw(p) if "blue_draw" in p else Opening(p) if "blue_opening" in p else None
    return run(p,ss,adviser)[0]


def train(back,stake):
    if stake>5 or max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-draw-1";d.mkdir(exist_ok=True);_,initial=check_gate(back,stake)
    file=anchor(st)
    if file is None:
        write(d/"decision.json",dict(best=0,first={},confirm=None,qualified=False,reason="no supported incumbent"));return
    base=read(file);plan=dict(source=sig(__file__),parent=sig(file),knobs=[list(x) for x in SETTINGS],calibrate=32,panels=[64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ranked=[];ss=seeds(f"BLUE-DRAW-FIT-{back}-{stake}",plan["calibrate"])
    for j,s in enumerate(SETTINGS,1):
        cfg=dict(source=plan["source"],calculator=sig(ROOT/".runtime/balatro_blue_draw.pyd"),view=sig(ROOT/"sim_public_view.py"),
                 cards=sig(ROOT/"native_hand_preview.py"),settings=list(s))
        p=dict(base,blue_draw=cfg,initial_attempt=sha(encode(initial)));cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=run(p,ss,Draw(p));write(f,rows);write(d/f"stats-{j}.json",stats)
        ranked.append(sum(r["win"] for r in read(f)));print("Draw screening",back,stake,j,ranked[-1],flush=True)
    j=int(np.argmax(ranked))+1;p=read(d/f"candidate{j:02}.json");held={};b=None
    for label,n in zip(("A","B"),plan["panels"]):
        panel=seeds(f"BLUE-DRAW-HELD-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,evaluate(base,panel))
        f=d/f"held-{label}-{j}.json"
        if not f.exists():
            rows,stats=run(p,panel,Draw(p));write(f,rows);write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held);print("Draw validation",back,stake,label,held[label],flush=True)
        if label=="B":b=held[label]
        if label=="A" and held[label]["improved"]<=held[label]["lost"]:break
    good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=j,first={str(j):held["A"]},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
