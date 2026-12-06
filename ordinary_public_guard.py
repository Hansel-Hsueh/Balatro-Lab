"""Calibrate public blind-survival search around a trained ordinary-deck policy."""
import argparse
from collections import Counter
import numpy as np
from achievement_decks import check_gate,inventory,stage_path
from achievement_gate import certified
from achievement_shared import ordinary
from az_campaign import ROOT,actioncode,read,seeds,sig,write
from copy_blue_select import paired
from ladder_store import encode,sha
from market_assess import regular_games
from public_neural_round import from_native,from_observation,simulator

SETTINGS=[(1,1,16),(2,2,16),(3,3,24),(1,3,32)]


def validate(p):
    cfg=p["public_guard"]
    assert cfg["source"]==sig(__file__) and cfg["public_engine"]==sig(ROOT/".runtime/balatro_public_rounds.pyd")
    assert cfg["reconstruction"]==sig(ROOT/"public_neural_round.py")


def match_action(ops,cmd):
    k,bits=cmd.split();bits=int(bits)
    for j in np.flatnonzero(ops[:,0]==21):
        if k=="play" and int(ops[j,5])&0xffffffff==bits:return int(j),0
    typ=3 if k=="play" else 4
    for j in np.flatnonzero(ops[:,0]==typ):
        row=ops[j];allowed=int(row[4])&0xffffffff;required=int(row[5])&0xffffffff
        if required&bits==required and not bits&~allowed and row[2]<=bits.bit_count()<=row[3]:
            return int(j),bits
    return None


class Guard:
    def __init__(self,p):
        validate(p);self.start,self.hands,self.worlds=p["public_guard"]["settings"]
        self.buffers={};self.stats=Counter()

    def search(self,cases,back,stake):
        if not cases:return []
        out=[]
        for off in range(0,len(cases),12):
            jobs=cases[off:off+12];n=len(jobs)
            if n not in self.buffers:
                self.buffers[n]=simulator.VecEnv(n,backs=[back],stakes=[stake],seed=4889,endless=False,max_ante=8,
                       threads=3,play_candidates=8,deck_tokens=False,snapshot_prob=0.,allow_skip=False,build_previews=False,order_gain=False,order_label_rate=0.)
            e=self.buffers[n];e.install_worlds([g for g,cmd in jobs])
            op=[];cm=[];valid=[]
            for i,(_,cmd) in enumerate(jobs):
                move=match_action(e.ops[i,:e.n_ops[i]],cmd);valid.append(move is not None)
                j,b=move if move is not None else (0,0);op.append(j);cm.append(b)
            result=e.guard_moves(op,cm,[0]*n,self.worlds,1)
            for i,row in enumerate(result):
                cmd=jobs[i][1];override=None
                if valid[i] and row[3]:
                    pick=actioncode(e.ops[i,row[0]],row[1],row[2])
                    if pick!=cmd:override=pick
                out.append(override)
        self.stats["searched"]+=len(cases)
        return out

    def apply(self,e,active,op,cm,ds,back,stake):
        f=e.glob_f
        idx=np.flatnonzero(active&(e.glob_i[:,0]==1)&(np.rint(f[:,0]*8)>=self.start)&(np.rint(f[:,5]*5)<=self.hands)&(f[:,13]==0))
        jobs=[];positions=[]
        for i in idx:
            row=e.ops[i,op[i]]
            if row[0] not in (3,4,21):continue
            raw=e.game(int(i)).encode(0,True,False,False)
            pair=from_observation(raw,back,stake)
            if not pair:continue
            _,world=pair;cmd=actioncode(row,cm[i],ds[i]);jobs.append((world,cmd));positions.append(i)
        for i,action in zip(positions,self.search(jobs,back,stake)):
            if not action:continue
            move=match_action(e.ops[i,:e.n_ops[i]],action)
            if move is not None:
                op[i],cm[i]=move;ds[i]=0;self.stats["changed"]+=1

    def native(self,v,action,reason):
        if (v["state"]!="SELECTING_HAND" or v["ante"]<self.start or v["hands"]>self.hands or
                not action.startswith(("play ","discard "))):return action,reason
        pair=from_native(v)
        if not pair:return action,reason
        result=self.search([(pair[1],action)],v["deck"],v["stake"])[0]
        return (result,"public_blind_search") if result and result in v["legal"] else (action,reason)


def evaluate(p,ss):
    return regular_games(p,ss,after_guard=Guard(p))[0]


def main(back,stake):
    if max(inventory().get(back,{}),default=0)+1!=stake or certified(back,stake)[0]>=24:return
    _,base=check_gate(back,stake);st=stage_path(back,stake)
    parent=read(st/"shared-1/candidate.json") if (st/"shared-1/gate.json").exists() else base
    assert not any(k in parent for k in ("phase_choices","budget","tag_weights","round_policy","spend_backbone_source","market_student"))
    d=st/"public-guard-1";d.mkdir(exist_ok=True)
    plan=dict(source=sig(__file__),parent=sha(encode(parent)),base=sha(encode(base)),settings=[list(s) for s in SETTINGS],
              selection_openings=96,checks=[80,96])
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    ss=seeds(f"PUBLIC-COMBAT-CALIBRATE-{back}-{stake}",96)
    baseline=d/"train-incumbent.json"
    if not baseline.exists():write(baseline,ordinary(parent,ss))
    ranks=[]
    for j,choice in enumerate(SETTINGS,1):
        p={k:parent[k] for k in ("back","stake","source","engine","backbone","w","parent")}
        p.update(lowrank=parent.get("lowrank",""),initial_attempt=plan["base"],public_guard=dict(source=plan["source"],
            parent=plan["parent"],public_engine=sig(ROOT/".runtime/balatro_public_rounds.pyd"),reconstruction=sig(ROOT/"public_neural_round.py"),settings=list(choice)))
        cp=d/f"candidate{j:02}.json"
        if cp.exists():assert read(cp)==p
        else:write(cp,p)
        f=d/f"train-{j}.json"
        if not f.exists():
            rows,stats=regular_games(p,ss,after_guard=Guard(p));write(f,rows);write(d/f"stats-{j}.json",stats)
        pr=paired(read(f),read(baseline));ranks.append(pr["wins"])
        print("Visible blind search",back,stake,j,pr,flush=True)
    best=int(np.argmax(ranks))+1;p=read(d/f"candidate{best:02}.json");held={}
    for label,n in zip(("A","B"),plan["checks"]):
        ss=seeds(f"PUBLIC-COMBAT-STUDY-{back}-{stake}-{label}",n);ref=d/f"baseline-{label}.json"
        if not ref.exists():write(ref,ordinary(parent,ss))
        f=d/f"held-{label}-{best}.json"
        if not f.exists():
            rows,stats=regular_games(p,ss,after_guard=Guard(p));write(f,rows);write(d/f"stats-{label}.json",stats)
        held[label]=paired(read(f),read(ref));write(d/"development.json",held)
        if held[label]["wins"]<=held[label]["baseline"]:break
    b=held.get("B");good=bool(b and b["improved"]>b["lost"])
    write(d/"decision.json",dict(best=best,first={str(best):held["A"]},confirm=b,qualified=good))
    if good and certified(back,stake)[0]<24:
        from achievement_budget_gate import qualify
        qualify(back,stake,folder=d.name,alternative=evaluate)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("back");parser.add_argument("stake",type=int)
    a=parser.parse_args();main(a.back,a.stake)
