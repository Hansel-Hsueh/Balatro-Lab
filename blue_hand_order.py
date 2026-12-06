"""Evaluate visible five-card plays and a single normal drag before committing the scoring hand."""
from collections import defaultdict, Counter
from functools import lru_cache
from itertools import combinations
import sys
import numpy as np
from az_campaign import ROOT,actioncode,make_env,read,seeds,sig,write
from achievement_decks import check_gate,inventory,stage_path,proof
from achievement_gate import certified
from blue_build_value import base_actor,incumbent
from copy_blue_select import paired
from ladder_store import encode,sha,verdict
from native_hand_preview import visible_scores
from sim_public_view import round_view

SETTINGS=[(2,1,.10),(4,2,.18),(1,3,.29)]
SPECIAL={"j_photograph","j_hanging_chad","j_sock_and_buskin","j_dusk","j_baron","j_mime","j_bloodstone","j_ancient","j_triboulet",
         "j_walkie_talkie","j_fibonacci","j_scholar","j_smiley","j_odd_todd","j_lusty_joker","j_greedy_joker","j_gluttenous_joker","j_wrathful_joker"}


def validate(p):
    cfg=p["blue_hand_order"]
    assert cfg["source"]==sig(__file__) and cfg["scorer"]==sig(ROOT/".runtime/balatro_visible_preview.pyd")
    assert cfg["view"]==sig(ROOT/"native_hand_preview.py") and len(cfg["settings"])==3


def face(card):
    return tuple(card.get(k) for k in ("suit","rank","key","edition","seal","debuff","perma_bonus","forced"))


def stamp(v,hand=None):
    return (v["ante"],v["round"],v["hands"],v["discards"],tuple(face(c) for c in (v["hand"] if hand is None else hand)))


@lru_cache(512)
def legal_masks(n,forced,allowed,lo,hi):
    return tuple(m for size in range(lo,min(hi,n)+1) for subset in combinations(range(n),size)
                 if (m:=sum(1<<j for j in subset))&forced==forced and not m&~allowed)


def drag(hand,i,j):
    order=list(range(len(hand)));order.insert(j,order.pop(i))
    return [hand[k] for k in order],order


def moved(mask,order):
    return sum(1<<i for i,k in enumerate(order) if mask&(1<<k))


def evaluate_hand(v,action,plays,can_drag,settings):
    word,number=action.split();base=int(number)
    if not plays or len(plays)>2048 or not 2<=len(v["hand"])<=12 or v["current"] in ("bl_pillar","bl_amber_acorn","bl_hook"):return None
    if any(c.get("hidden") or c.get("unknown_face") for c in v["hand"]):return None
    minante,limit,margin=settings
    if v["ante"]<minante or v["hands"]>limit:return None
    needed=max(1.,v["blind"]-v["chips"]);discard=word=="discard"
    if discard and v["hands"]>1:return None
    if not discard:
        check=visible_scores(v,[base],4)
        if not check or check[0][2]>=needed:return None
        if v["hands"]>1 and check[0][1]*v["hands"]>needed*1.45:return None
    scored=visible_scores(v,plays,2)
    if not scored:return None
    def utility(row):
        return min(1.,row[1]/needed)+.4*row[4]+.1*min(1.,row[2]/needed)
    best=sorted(scored,key=lambda x:(-utility(x),not (x[0]==base and not discard),x[0].bit_count(),x[0]))[:4]
    choices=[(utility(r),None,r[0],v) for r in best]
    special=any(j.get("key") in SPECIAL and not j.get("debuff") for j in v.get("jokers") or []) or any(
        c.get("edition") or c.get("seal")=="Red" or c.get("key") in ("m_mult","m_glass","m_lucky","m_steel") for c in v["hand"])
    if special and can_drag:
        by_move=defaultdict(set)
        for r in best:
            ix=[i for i in range(len(v["hand"])) if r[0]&(1<<i)]
            for i in ix:
                for j in ix:
                    if i!=j:by_move[i,j].add(r[0])
        for (i,j),options in by_move.items():
            new,order=drag(v["hand"],i,j);view=dict(v,hand=new)
            masks=[moved(m,order) for m in sorted(options)]
            out=visible_scores(view,masks,2)
            if out is not None:choices.extend((utility(r),(i,j),r[0],view) for r in out)
    choices.sort(key=lambda x:(-x[0],x[1] is not None,x[2].bit_count(),x[2]));top=choices[:3]
    initial=visible_scores(v,[base],16)[0] if not discard else None
    before=utility(initial) if initial else 0.;pick=None
    for _,order,mask,view in top:
        if not order and mask==base and not discard:continue
        r=visible_scores(view,[mask],16)[0];u=utility(r)
        if discard:
            if r[2]<needed:continue
        elif not (r[2]>=needed and initial[2]<needed):
            if u<before+margin or r[2]+1e-6<initial[2]*.90 or r[1]<initial[1]*(1+margin*.6):continue
        if pick is None or u>pick[0]:
            pick=u,order,mask,view
    if pick is None:return None
    _,order,mask,view=pick
    return (f"move_hand {order[0]} {order[1]}",(stamp(view),mask)) if order else (f"play {mask}",None)


class Adviser:
    def __init__(self,p):
        validate(p);self.settings=p["blue_hand_order"]["settings"];self.waiting={};self.stats=Counter()

    def decision(self,i,v,action,plays,can_drag):
        follow=self.waiting.pop(i,None)
        if follow and stamp(v)==follow[0] and follow[1] in plays:
            self.stats["drag_finishes"]+=1;return f"play {follow[1]}"
        if not action.startswith(("play ","discard ")):return action
        answer=evaluate_hand(v,action,plays,can_drag,self.settings)
        if answer is None:return action
        change,follow=answer
        if follow:self.waiting[i]=follow
        self.stats["drags" if follow else "different_plays"]+=1
        return change

    def native(self,v,action,reason):
        if v["state"]!="SELECTING_HAND":return action,reason
        plays=sorted(int(code[5:]) for code in v["legal"] if code.startswith("play "))
        ok=any(k.startswith("move_hand ") for k in v["legal"])
        move=self.decision(0,v,action,plays,ok)
        if move in v["legal"] and move!=action:return move,"visible_hand_order"
        return action,reason

    def apply(self,e,active,op,cm,ds,p):
        minante,limit,_=self.settings
        relevant=active&(e.glob_i[:,0]==1)&(np.rint(e.glob_f[:,0]*8)>=minante)&(np.rint(e.glob_f[:,5]*5)<=limit)
        for i in np.flatnonzero(relevant):
            ops=e.ops[i,:e.n_ops[i]];row=ops[op[i]]
            if row[0] not in (3,4,21) and i not in self.waiting:continue
            if i not in self.waiting:
                if row[0]==4 and e.glob_f[i,5]>.21:continue
                if row[0]==21 and e.ops_f[i,op[i],2]>=.999:continue
            g=e.game(int(i));v=round_view(g.encode(0,True,False,False),p["back"],p["stake"])
            if not v:continue
            raw=np.flatnonzero(ops[:,0]==3);reorder=np.flatnonzero(ops[:,0]==20)
            if len(raw)!=1:continue
            play=ops[raw[0]]
            masks=legal_masks(len(v["hand"]),int(play[5])&0xffffffff,int(play[4])&0xffffffff,int(play[2]),int(play[3]))
            cmd=actioncode(row,cm[i],ds[i]);chosen=self.decision(int(i),v,cmd,masks,len(reorder)==1)
            if cmd==chosen:continue
            tokens=chosen.split()
            if tokens[0]=="play":op[i],cm[i],ds[i]=raw[0],int(tokens[1]),0
            else:op[i],cm[i],ds[i]=reorder[0],1<<int(tokens[1]),int(tokens[2])


def evaluate(p,seeds_in):
    a,c=base_actor(p);adviser=Adviser(p) if "blue_hand_order" in p else None
    if "blue_value" in p:
        from blue_build_value import Controller
        a=Controller(a,p)
    n=len(seeds_in);back,stake=p["back"],p["stake"]
    e=make_env(c,num_envs=n,seed=92554,backs=[back],stakes=[stake],endless=False,max_ante=8,threads=4,snapshot_prob=0.,
               practice_prob=0.,order_label_rate=0.,allow_skip="budget" in p)
    e.set_seeds(list(range(n)),seeds_in);active=np.ones(n,bool);result=[None]*n;tapes=[[] for _ in seeds_in]
    for _ in range(1800):
        if not active.any():break
        op,cm,ds,_=a.act(e,active)
        if "budget" in p:
            r=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),p["guard"],1))
            op,cm,ds=r[:,0].astype(np.int32),r[:,1].astype(np.uint32),r[:,2].astype(np.int32)
        if adviser:adviser.apply(e,active,op,cm,ds,p)
        snap={}
        for i in np.flatnonzero(active):
            raw=actioncode(e.ops[i,op[i]],cm[i],ds[i]);tapes[i].append(raw)
            if e.glob_f[i,0]==1 and e.glob_f[i,29]>.5 and e.ops[i,op[i],0]==6:snap[i]=e.game(int(i)),raw
        _,done,tr=e.step(op,cm,ds);assert not (tr&active).any()
        episodes={v[0]:v for v in e.pop_episodes()};last=e.audit_last()
        for i in np.flatnonzero(active&done):
            v=episodes[i];pr=proof(last[i],snap.get(i));win=verdict(pr)
            assert bool(win)==v[5] and v[1]==seeds_in[i] and v[2:4]==(back,stake) and not v[9] and not v[10]
            result[i]=dict(seed=seeds_in[i],back=back,stake=stake,win=win,proof=pr,tape=tapes[i],truncated=False,error=False)
            active[i]=False
    assert not active.any() and not e.invalid_actions()
    return result,dict(adviser.stats) if adviser else {}


def exam(p,ss):
    return evaluate(p,ss)[0]


def train(back,stake):
    assert stake<=5
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    st=stage_path(back,stake);d=st/"blue-hands-1";d.mkdir(exist_ok=True);_,initial=check_gate(back,stake)
    parent=incumbent(st);base=read(parent)
    plan=dict(source=sig(__file__),parent=sig(parent),settings=SETTINGS,selection=48,validation=[64,80])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    panel=seeds(f"BLUE-HAND-CALIBRATE-{back}-{stake}",plan["selection"]);ranks=[]
    for j,knobs in enumerate(SETTINGS,1):
        p=dict(base,initial_attempt=sha(encode(initial)),blue_hand_order=dict(settings=knobs,source=plan["source"],
               scorer=sig(ROOT/".runtime/balatro_visible_preview.pyd"),view=sig(ROOT/"native_hand_preview.py")))
        cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=evaluate(p,panel);write(f,rows);write(d/f"stats-{j}.json",stats)
        ranks.append(sum(r["win"] for r in read(f)));print("Hand calibration",back,stake,j,ranks[-1],flush=True)
    best=int(np.argmax(ranks))+1;p=read(d/f"candidate{best:02}.json");held={};confirm=None
    for label,n in zip(("A","B"),plan["validation"]):
        ss=seeds(f"BLUE-HAND-VALIDATE-{back}-{stake}-{label}",n);assert not set(ss)&set(panel)
        ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,exam(base,ss))
        f=d/f"held-{label}-{best}.json"
        if not f.exists():
            rows,stats=evaluate(p,ss);write(f,rows);write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        print("Hand validation",back,stake,label,held[label],flush=True)
        if label=="B":confirm=held[label]
        if held[label]["improved"]<=held[label]["lost"]:break
    good=bool(confirm and confirm["improved"]>confirm["lost"])
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=confirm,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=exam)


if __name__=="__main__":train(sys.argv[1],int(sys.argv[2]))
