"""Compare public same-hand kicker choices after the incumbent's tactical guard."""
import argparse
from collections import Counter
import numpy as np
from az_campaign import ROOT, az, read, write, sig, summ
from copy_session import OUT
from copy_portfolio import PortfolioActor
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from native_hand_preview import kicker_choice
from sim_public_view import round_view


def sources():
    files=["copy_kickers.py","native_hand_preview.py","sim_public_view.py","native_preview/src/lib.rs",
           "native_preview/src/kickers.rs",".runtime/balatro_visible_preview.pyd"]
    return {f:sig(ROOT/f) for f in files}


class KickerActor(PortfolioActor):
    def __init__(self,*args,p,**kwargs):
        super().__init__(*args,p=p,**kwargs)
        self.cap=p["kicker_worlds"];self.guard=p["guard"];self.mark={}
        self.events=Counter()

    def act(self,e,active):
        op,cm,ds,grad=super().act(e,active)
        v=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),self.guard,1))
        op=v[:,0].astype(np.int32);cm=v[:,1].astype(np.uint32);ds=v[:,2].astype(np.int32)
        for i in np.flatnonzero(active & (e.glob_i[:,0]==1) & (e.glob_f[:,5]>.21)):
            i=int(i);f=e.glob_f[i];rows=e.ops[i,:e.n_ops[i]]
            row=rows[op[i]]
            if row[0] not in (3,21):continue
            mask=(int(row[5]) & 0xffffffff)|int(cm[i])
            stamp=(round(f[0]*8),round(f[1]*24))
            if mask.bit_count()>=5 or self.mark.get(i)==stamp or f[154]>0:continue
            if row[0]==21 and e.ops_f[i,op[i],2]>.95:continue
            self.mark[i]=stamp
            g=e.game(i)
            obs=g.encode(0,True,False,False)
            public=round_view(obs,"b_plasma",int(e.glob_i[i,1]))
            if public is None:continue
            legal=[int(s.split()[1]) for s in g.legal_codes() if s.startswith("play ")]
            if mask not in legal:continue
            first=kicker_choice(public,mask,legal,self.cap)
            self.events["tried"]+=1
            if first!=mask:
                raw=np.flatnonzero(rows[:,0]==3)
                assert len(raw)==1 and first in legal
                op[i],cm[i],ds[i]=raw[0],first,0
                self.events["changed"]+=1
        self.stats.update(self.events)
        return op,cm,ds,grad


def games(m,c,p,panel,batch):
    delta=Delta();delta.restore(p["delta"]);delta.eval();stats={}
    rows,_=run(m,c,panel,p["w"],0,p["level"],batch,False,0,p["look"],True,stake=p["stake"],
               actor_cls=KickerActor,actor_kw=dict(p=p,net=delta,stats=stats),skip=True)
    print("Kicker comparisons",stats,flush=True)
    return rows


def main():
    q=argparse.ArgumentParser()
    q.add_argument("verb",choices=["dev","gate"])
    q.add_argument("--p",required=True);q.add_argument("--out",required=True);q.add_argument("--panel")
    a=q.parse_args();p=read(a.p)
    if "kicker_worlds" not in p:p=dict(p,kicker_worlds=[4,10],kicker_source=sources())
    assert p["kicker_source"]==sources() and p["engine"]==sig(az.__file__)
    d=OUT/a.out;d.mkdir(exist_ok=False);write(d/"candidate.json",p);m,c=deploy(p)
    if a.verb=="gate":
        import copy_decisions
        from copy_curriculum import registry,source_unchanged,checked
        s,_=registry();assert source_unchanged()
        checked(s,p["stake"],p);copy_decisions.play=games
        return copy_decisions.gate(s,p["stake"],p,m,c,d)
    panel=read(a.panel)["seeds"];write(d/"plan.json",dict(seeds=panel,input=sig(a.p)))
    rows=games(m,c,p,panel,len(panel));write(d/"games01.json",rows);write(d/"summary.json",summ(rows))
    print(summ(rows),flush=True)


if __name__=="__main__":
    main()
