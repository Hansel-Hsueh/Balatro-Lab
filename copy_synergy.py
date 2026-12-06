"""Fit public card and build interactions by paired whole-game policy search."""
import argparse
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

from az_campaign import Actor, WEIGHTS, read, seeds, sig, summ, write
from copy_session import OUT
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_market import SurvivalLook
from ladder_options import NetOptions
from ladder_population import roll
from native_visible import CENTER


N = 21
def idof(key):
    return CENTER[key]


def interactions(o, table):
    ints = o.tok_i.numpy()
    vals = o.tok_f.numpy()
    rows = o.ops.numpy()
    actions = rows[:,:,0]
    f = o.glob_f.numpy()
    n = len(ints)
    index = np.arange(n)[:,None]
    t = rows[:,:,1].clip(0,ints.shape[1]-1)
    ids = ints[index,t,1]
    item = vals[index,t]
    owned = ints[:,:,0] == 2
    def has(k):
        return np.any(owned & (ints[:,:,1]==idof("j_"+k)),axis=1)[:,None]
    def isid(k):
        return ids==idof(k)
    cash,ante = f[:,7,None]*25, f[:,0,None]*8
    buy = ((actions==8)|(actions==15)).astype(np.float32)
    take = buy + (actions==9)
    sell = (actions==6).astype(np.float32)
    trade = buy - sell
    early = (8-ante)/7
    joker = (ids>=2)&(ids<152)
    safe = np.minimum(f[:,159,None],f[:,156,None]).clip(0,2)
    risky = (1.20-safe).clip(0,1.2)
    out = np.zeros((*actions.shape,N),np.float32)
    v = table[0][(ids-2).clip(0,149)] + (2*early-1) * table[1][(ids-2).clip(0,149)]
    out[:,:,0] = trade*joker*v.clip(-.3,.3)*8.
    out[:,:,1] = trade*(isid("j_bull")*((cash/30).clip(.3,2)) +
                         isid("j_stuntman")*(1.4-.4*ante/8))
    out[:,:,2] = trade*(isid("j_photograph")*has("hanging_chad") + isid("j_hanging_chad")*has("photograph"))
    out[:,:,3] = trade*(isid("j_hack")*has("wee") + isid("j_wee")*(1+has("hanging_chad").astype(float)))
    out[:,:,4] = trade*(isid("j_blueprint")|isid("j_brainstorm"))*(.75+risky)
    final = (ante>=6)
    out[:,:,5] = trade*final*(isid("j_mr_bones")|isid("j_luchador"))*(.4+risky)
    out[:,:,6] = (actions==10)*(isid("v_grabber")|isid("v_nacho_tong")|isid("v_paint_brush")|isid("v_palette"))
    out[:,:,7] = (actions==10)*(isid("v_hieroglyph")|isid("v_petroglyph"))*(ante>=3)*(safe>.42)
    econ_keys = ("j_golden","j_mail","j_rocket","j_cloud_9","j_business","j_reserved_parking","j_trading")
    econ = np.isin(ids,[idof(k) for k in econ_keys])
    out[:,:,8] = trade*econ*early*(1.+.5*(cash<20))
    out[:,:,9] = (actions==12)*has("bull")*(1.6-(cash/90).clip(0,1.5))
    out[:,:,10] = (actions==12)*(cash>9)*((cash-6)/20).clip(0,2)*risky*(.4+.6*ante/8)
    out[:,:,11] = take*(isid("c_hermit")|isid("c_temperance")|isid("c_fool"))*(.5+early)
    out[:,:,12] = buy*(ints[index,t,6]==3)*(1.35-.8*ante/8)
    out[:,:,13] = take*(isid("c_saturn")*has("runner") + isid("c_uranus")*has("trousers") +
                        isid("c_mercury")*has("square"))
    play = actions==21
    hold = f[:,5,None] * 5
    out[:,:,14] = play*(rows[:,:,2]==4)*has("square")*(.4+early)
    out[:,:,15] = (actions==4)*has("banner")*(f[:,6,None]<.61)
    # Score-aware play features reward preserving blue seals and gold/steel cards
    # among otherwise similar legal plays. Unknown card tokens contribute zero.
    hand_n = min(ints.shape[1],32)
    mask = rows[:,:,5].astype(np.uint32)[:,:,None]
    selected = (mask & (np.uint32(1)<<np.arange(hand_n,dtype=np.uint32))) != 0
    hand = ints[:,:hand_n]
    available = (hand[:,:,0]==1)[:,None,:]
    keep = (~selected)&available
    use = selected&available
    seals = hand[:,None,:,6]
    enhancements = hand[:,None,:,4]
    clear = o.ops_f[:,:,2].numpy()
    out[:,:,16] = play*((keep & (seals==3)).sum(-1))*clear
    out[:,:,17] = play*((keep & (enhancements==7)).sum(-1))*clear*(.5+early)
    out[:,:,18] = play*((use & (hand[:,None,:,3]==2)).sum(-1))*has("wee")
    out[:,:,19] = play*clear*(.4+early)*(hold>=2)
    out[:,:,20] = (actions==4)*(hold>1)*(f[:,21,None]<.26)*(safe<1.)
    return out


class SynergyModel(NetOptions):
    def __init__(self, base, delta, p, variants):
        super().__init__(base,delta,p,[p["option"]])
        self.variants = np.asarray(variants,np.float32)
        self.table = np.asarray(p["joker_effects"],np.float32)
        self.assignment = None

    def encode(self,o,T=None,O=None):
        cls,tok,oe,lg = super().encode(o,T,O)
        terms = interactions(o,self.table)
        shift = np.einsum("bod,bd->bo",terms,self.variants[self.assignment])
        return cls,tok,oe,lg+torch.from_numpy(shift)


class SynergyActor(Actor):
    def __init__(self,w,model,train,rng,look=0,*,p,net,variants):
        self.core=SynergyModel(model,net,p,variants)
        super().__init__(w,self.core,False,rng)
        if look:
            self.look=SurvivalLook(model,torch.load(WEIGHTS,map_location="cpu",weights_only=True),look,p["market"])

    def set_options(self,ids):
        self.ids=ids

    def act(self,e,active):
        simple=(e.n_ops==1)&(e.ops[:,0,2]==0)&(e.ops[:,0,6]==0)
        selected=np.flatnonzero(active & ~simple)
        self.core.which=np.zeros(len(selected),int)
        self.core.assignment=self.ids[selected]
        return super().act(e,active)

    def __del__(self):
        if hasattr(self,"core"):
            self.core.hk.remove()


def games(m,c,p,ss,variants,assigned,training):
    head=Delta()
    head.restore(p["delta"])
    head.eval()
    rows,_=roll(m,c,ss,p["w"],6 if training else p["guard"],p["level"],min(104,len(ss)),False,0,
                0 if training else p["look"],not training,stake=p["stake"],actor_cls=SynergyActor,
                actor_kw=dict(p=p,net=head,variants=variants),skip=True,option_ids=np.array(assigned))
    return rows


def main():
    q=argparse.ArgumentParser()
    q.add_argument("verb",choices=["train","dev","gate"])
    q.add_argument("--p",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--table")
    q.add_argument("--panel")
    q.add_argument("--rounds",type=int,default=26)
    a=q.parse_args()
    p=read(a.p)
    d=OUT/a.out
    m,c=deploy(p)
    if a.verb!="train":
        assert p["synergy_src"]==sig(__file__)
        d.mkdir(exist_ok=False)
        write(d/"candidate.json",p)
        if a.verb=="gate":
            from copy_curriculum import registry,source_unchanged,checked
            import copy_decisions
            s,_=registry()
            assert source_unchanged()
            checked(s,p["stake"],p)
            copy_decisions.play=lambda m,c,p,ss,b:games(m,c,p,ss,[p["synergy"]],[0]*len(ss),False)
            return copy_decisions.gate(s,p["stake"],p,m,c,d)
        ss=read(a.panel)["seeds"]
        write(d/"plan.json",dict(seeds=ss,input=sig(a.p)))
        rows=games(m,c,p,ss,[p["synergy"]],[0]*len(ss),False)
        write(d/"games01.json",rows)
        write(d/"summary.json",summ(rows))
        print("Development",summ(rows),flush=True)
        return
    d.mkdir(exist_ok=True)
    table=np.array(read(a.table)["coefficients"])@np.array([.76,.24])
    p=dict(p,joker_effects=table.tolist(),synergy_src=sig(__file__))
    plan=dict(source=sig(__file__),base=sig(a.p),table=sig(a.table),rounds=a.rounds,n=32,dirs=5,
              dev_checkpoints=[a.rounds//2,a.rounds],confirmation="best paired development score vs portfolio R10")
    if (d/"plan.json").exists():
        assert read(d/"plan.json")==plan
    else:
        write(d/"plan.json",plan)
    mu=np.zeros(N)
    mom=np.zeros(N)
    var=np.zeros(N)
    for i in range(a.rounds):
        current=d/f"candidate{i+1:02}.json"
        statsfile=d/f"stats{i+1:02}.json"
        if current.is_file():
            p=read(current)
            mu=np.array(p["synergy"])
            stats=read(statsfile)
            mom,var=np.array(stats["mom"]),np.array(stats["var"])
            continue
        start=time.monotonic()
        rng=np.random.default_rng(551839+i)
        dirs=np.linalg.qr(rng.normal(size=(N,5)))[0].T*N**.5
        sigma=.83/(1+.018*i)
        pop=np.vstack([mu+sigma*dirs,mu-sigma*dirs,mu[None]]).clip(-3.8,3.8)
        panel=seeds("BLUE-SYNERGY-PAIR-DEC03",32,i*32)
        starts,which=[],[]
        for seed in panel:
            for j in rng.permutation(len(pop)):
                starts.append(seed);which.append(j)
        rows=games(m,c,p,starts,pop,which,True)
        value={j:{} for j in range(len(pop))}
        for r in rows:
            value[r["option"]][r["seed"]]=r["win"]+.032*min(8,r["ante"])
        scores=np.array([[value[j][s] for s in panel] for j in value])
        grad=((scores[:5]-scores[5:10]).mean(1)@dirs)/(5*sigma)
        mom=.64*mom+.36*grad;var=.88*var+.12*grad**2
        mu=np.clip(.991*mu+.26*(mom/(1-.64**(i+1)))/(np.sqrt(var/(1-.88**(i+1)))+.014),-3.,3.)
        p=dict(p,synergy=mu.tolist(),synergy_training=dict(round=i+1,games=(i+1)*len(rows),seeds=(i+1)*32))
        write(d/f"games{i+1:02}.json",rows)
        write(statsfile,dict(mom=mom.tolist(),var=var.tolist(),mean=scores.mean(1).tolist(),sec=time.monotonic()-start))
        write(current,p)
        print("Synergy fit",i+1,"games",len(rows),"seconds",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
