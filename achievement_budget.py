"""Train ordinary deck economics with matched whole-game outcomes at a failed stake."""
import argparse
import os
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from achievement_decks import check_gate, episodes as original_episodes, proof, stage_path
from az_campaign import Actor, ROOT, az, actioncode, make_env, read, seeds, sig, write
from copy_blue_select import paired
from ladder_finetune import deploy
from ladder_store import encode, sha, verdict
from native_visible import CENTER


D=20
def budget_features(o):
    ti=o.tok_i.numpy();vf=o.tok_f.numpy();f=o.glob_f.numpy();ops=o.ops.numpy()
    kind=ops[:,:,0];idx=np.arange(len(kind))[:,None];at=ops[:,:,1].clip(0,ti.shape[1]-1)
    key=ti[idx,at,1];it=vf[idx,at];money=f[:,7,None]*25;ante=f[:,0,None]
    def group(words):
        return np.isin(key,[CENTER[w] for w in words.split()])
    def holds(k):
        return np.any((ti[:,:,0]==2)&(ti[:,:,1]==CENTER[k]),axis=1)[:,None]
    buy=((kind==8)|(kind==15)).astype(np.float32);sell=(kind==6);acquire=buy+.8*(kind==9)
    change=buy-.75*sell
    risk=(1.2-np.minimum(f[:,159,None],f[:,156,None])).clip(0,1.2)*(f[:,33,None]>.5)
    early=1.-ante
    n_jokers=f[:,11,None]*5
    z=np.zeros((*kind.shape,D),np.float32)
    z[:,:,0]=change*group("j_gros_michel j_half j_abstract j_mystic_summit j_popcorn j_misprint j_raised_fist j_jolly")*(early+.25)*(n_jokers<4)
    z[:,:,1]=change*group("j_green_joker j_supernova j_ride_the_bus j_trousers j_fortune_teller j_red_card j_flash")*(.25+early)
    z[:,:,2]=change*group("j_hologram j_constellation j_cavendish j_blackboard j_card_sharp j_baseball j_obelisk j_madness j_stencil")*(.6+ante)
    z[:,:,3]=change*group("j_mail j_golden j_trading j_rocket j_cloud_9 j_business j_reserved_parking j_to_the_moon j_gift")*(1.3-.8*ante)
    z[:,:,4]=change*(group("j_photograph")*(1+holds("j_hanging_chad").astype(float))+
                      group("j_hanging_chad")*(1+holds("j_photograph").astype(float)))
    z[:,:,5]=change*group("j_blueprint j_brainstorm j_burglar j_mr_bones")*(.65+.65*ante)
    z[:,:,6]=buy*((ti[idx,at,5]==4)*.9+(ti[idx,at,5]==1)*(.4+risk)+
                  (ti[idx,at,5]==2)*(.4+early)-.8*it[:,:,18]-.45*it[:,:,16]*early)
    z[:,:,7]=change*it[:,:,26].clip(-2,2)*(1+risk)
    z[:,:,8]=(kind==12)*((money-18)/15).clip(-1.2,2)
    z[:,:,9]=((kind==12)-(kind==13)*.65)*risk*(money>=7)
    z[:,:,10]=(kind==11)*(n_jokers<4)*(1.3-.6*ante)*((money+3)/11).clip(.4,1.4)
    z[:,:,11]=(kind==10)*group("v_grabber v_nacho_tong v_paint_brush v_palette v_wasteful")
    z[:,:,12]=(kind==10)*group("v_hieroglyph v_petroglyph v_directors_cut")*(ante>.35)
    z[:,:,13]=acquire*group("c_mercury c_pluto c_uranus c_jupiter c_saturn c_earth c_venus")
    z[:,:,14]=acquire*group("c_hermit c_temperance c_fool c_death c_hanged_man")
    z[:,:,15]=(kind==13)*early*((21-money)/15).clip(0,1.3)*(1-risk/1.2)
    z[:,:,16]=(kind==21)*o.ops_f[:,:,2].numpy()*(1.25-f[:,5,None])
    z[:,:,17]=(kind==4)*(f[:,6,None]>.22)*(f[:,21,None]<.26)
    z[:,:,18]=(kind==1)*early
    z[:,:,19]=(kind==1)*(money>=18)
    return z


class BudgetModel:
    def __init__(self,model,pop):
        self.model=model;self.options=np.asarray(pop,np.float32);self.which=None
    def __getattr__(self,k):return getattr(self.model,k)
    def encode(self,o,T=None,O=None):
        cls,tok,oe,logits=self.model.encode(o,T=T,O=O)
        l=logits.clone();ks=o.ops[:,:,0]
        for r in torch.where((ks==1).any(-1))[0].tolist():
            blind=torch.where(o.tok_i[r,:,0]==9)[0]
            tag=int(o.glob_i[r,6 if len(blind)>1 and o.tok_f[r,blind[1],2]>.5 else 5])
            ante=float(o.glob_f[r,0])*8;cash=float(o.glob_f[r,7])*25
            prior=-12.
            if tag==7 and ante<=3 and cash<36:prior=2.1
            elif tag==24 and cash>=20:prior=1.9
            elif tag in (4,5,6,13,17,21) and ante==1:prior=.65
            elif tag==3 and ante<5:prior=-1.1
            l[r,ks[r]==1]=l[r,torch.where(ks[r]==0)[0][0]]+prior
        delta=np.einsum("bod,bd->bo",budget_features(o),self.options[self.which])
        return cls,tok,oe,l+torch.from_numpy(delta)


def games(m,c,p,ss,pop,assignment,training):
    n=len(ss)
    e=make_env(c,num_envs=n,seed=3032,backs=[p["back"]],stakes=[p["stake"]],endless=False,max_ante=8,
               threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
    e.set_seeds(list(range(n)),ss);model=BudgetModel(m,pop)
    actor=Actor(p["w"],model,False,np.random.default_rng(30))
    active=np.ones(n,bool);rows=[None]*n;tapes=[[] for _ in ss]
    while active.any():
        ori=np.asarray(e.ops)
        nontrivial=active&((e.n_ops!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0))
        model.which=assignment[nontrivial]
        op,cm,ds,_=actor.act(e,active)
        best=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),6 if training else p["guard"],1))
        op=best[:,0].astype(np.int32);cm=best[:,1].astype(np.uint32);ds=best[:,2].astype(np.int32)
        selected=e.ops[np.arange(n),op];audit={}
        for i in np.flatnonzero(active):
            action=actioncode(selected[i],cm[i],ds[i])
            if not training:tapes[i].append(action)
            if selected[i,0]==6 and e.glob_f[i,0]==1 and e.glob_f[i,29]:audit[i]=(e.game(int(i)),action)
        _,done,tr=e.step(op,cm,ds);ends={r[0]:r for r in e.pop_episodes()};last=e.audit_last()
        assert not np.any(tr&active)
        for i in np.flatnonzero(done&active):
            ep=ends[i];pr=proof(last[i],audit.get(i));w=verdict(pr)
            assert w==ep[5] and ep[1]==ss[i] and ep[2]==p["back"] and ep[3]==p["stake"] and not ep[9] and not ep[10]
            rows[i]=dict(seed=ss[i],back=p["back"],stake=p["stake"],win=w,proof=pr,error=False,
                         truncated=False,option=int(assignment[i]))
            if not training:rows[i]["tape"]=tapes[i]
            active[i]=False
    assert e.invalid_actions()==0
    return rows


def match(m,c,p,ss,pop,assignment,train):
    result=[]
    for start in range(0,len(ss),112):
        result.extend(games(m,c,p,ss[start:start+112],pop,assignment[start:start+112],train))
    return result


def assess(d,label,p,m,c,panel,base=False):
    fp=d/(label+".json")
    if fp.is_file():return read(fp)
    rows=(original_episodes(m,c,p,panel)[0] if base else match(m,c,p,panel,[p["budget"]],
                                                              np.zeros(len(panel),int),False))
    write(fp,rows);print(label,sum(r["win"] for r in rows),"/",len(rows),flush=True);return rows


def main():
    q=argparse.ArgumentParser();q.add_argument("back");q.add_argument("stake",type=int);q.add_argument("--rounds",type=int,default=14)
    a=q.parse_args();wins,base=check_gate(a.back,a.stake);assert wins<24
    d=stage_path(a.back,a.stake)/"budget-1";d.mkdir(exist_ok=True)
    p=dict(base,guard=20,budget_source=sig(__file__),initial_attempt=sha(encode(base)),budget=[0.]*D,
           algorithm="paired all-deck economic specialists")
    tag=f"BUDGET-DECK-{a.back}-{a.stake}-01";plan=dict(base=p["initial_attempt"],source=p["budget_source"],
           rounds=a.rounds,groups=24,dirs=5,checkpoints=[a.rounds//2,a.rounds],tag=tag)
    if (d/"plan.json").exists():assert read(d/"plan.json")==plan
    else:write(d/"plan.json",plan)
    model,c=deploy(p);mu=np.zeros(D);mom=np.zeros(D);var=np.zeros(D)
    for i in range(a.rounds):
        cp=d/f"candidate{i+1:02}.json";statsfile=d/f"stats{i+1:02}.json"
        if cp.exists():
            p=read(cp);mu=np.array(p["budget"]);st=read(statsfile);mom=np.array(st["mom"]);var=np.array(st["var"]);continue
        rng=np.random.default_rng(64910+i)
        directions=np.linalg.qr(rng.normal(size=(D,5)))[0].T*D**.5
        sd=.88/(1+.02*i);pop=np.vstack([mu+sd*directions,mu-sd*directions,mu[None]]).clip(-4,4)
        cohort=seeds(tag,24,i*24);ss=[];ix=[]
        for s in cohort:
            for j in rng.permutation(len(pop)):
                ss.append(s);ix.append(j)
        rows=match(model,c,p,ss,pop,np.array(ix),True)
        values={j:{} for j in range(len(pop))}
        for r in rows:values[r["option"]][r["seed"]]=r["win"]+.036*min(8,r["proof"]["before_ante"])
        mat=np.array([[values[j][s] for s in cohort] for j in values])
        grad=(mat[:5]-mat[5:10]).mean(1)@directions/(5*sd)
        mom=.62*mom+.38*grad;var=.88*var+.12*grad**2
        mu=(.99*mu+.25*(mom/(1-.62**(i+1)))/(np.sqrt(var/(1-.88**(i+1)))+.018)).clip(-3,3)
        p=dict(p,budget=mu.tolist(),training=dict(round=i+1,n=(i+1)*len(rows)))
        write(d/f"games{i+1:02}.json",rows);write(statsfile,dict(mom=mom.tolist(),var=var.tolist()))
        write(cp,p);print("Economic fit",a.back,a.stake,i+1,len(rows),flush=True)
    panel=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-A",64)
    baseline=assess(d,"baseline-dev",base,model,c,panel,True);scores={}
    for i in plan["checkpoints"]:
        cfg=read(d/f"candidate{i:02}.json")
        scores[i]=paired(assess(d,f"dev-{i}",cfg,model,c,panel),baseline)
    best=max(scores,key=lambda i:scores[i]["wins"]);result=dict(first=scores,best=best,qualified=False)
    if scores[best]["improved"]>scores[best]["lost"]:
        panel=seeds(f"GENERIC-HELD-{a.back}-{a.stake}-B",80)
        b=assess(d,"baseline-confirm",base,model,c,panel,True)
        cfg=read(d/f"candidate{best:02}.json")
        result["confirm"]=paired(assess(d,"confirm",cfg,model,c,panel),b)
        result["qualified"]=result["confirm"]["improved"]>result["confirm"]["lost"]
    write(d/"decision.json",result);print(result,flush=True)


if __name__=="__main__":main()
