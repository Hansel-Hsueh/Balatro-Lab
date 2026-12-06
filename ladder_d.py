"""Versioned ladder stage B (Arc GPU, two-ply macro planning and stake-specific transfer).
Every call is foreground and finite. No access to the real game except the explicit gate backup.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='4'
import argparse,hashlib,sys,time,json
from pathlib import Path
import numpy as np
import torch
from az_campaign import read,write,sig,init_model,ROOT,WEIGHTS,SHA,K,seeds,summ,az
from ladder_train import new_stake
from ladder_policy import Specialist,NetAdapter,P
from ladder_sim import run
from ladder_market import SurvivalLook as BeliefLook
from ladder_ov import OVEncoder
from ladder_store import Store,encode,sha,verdict
FILES=['ladder_d.py','ladder_market.py','ladder_b.py','ladder_sim.py','ladder_policy.py','ladder_ov.py','ladder_search.py','az_campaign.py','az_look.py','az_tape.py']
def signature():return {name:sig(ROOT/name) for name in FILES}
def mk(p,version,guard,look,level):
 return {**p,'engine_binary':sig(az.__file__),'code_hashes':signature(),'algorithm':'OV-stage-B','mode':1,'version':version,'guard':guard,'look':look,'level':level,'backbone':SHA}
class BActor(Specialist):
 def __init__(self,w,model,train,rng,look=0,extra=None,mode=1,more=False,macro=None):
  super().__init__(w,model,train,rng,look=0,extra=extra,mode=mode)
  if look:
   ck=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
   self.look=BeliefLook(model,ck,look,macro)
def init():
 m,c=init_model(4);m.encoder=OVEncoder(m.encoder,'a020p');return m,c
def games(m,c,p,panel,batch,train=False,randomkey=0):
 return run(m,c,panel,p['w'],8 if train else p['guard'],p['level'],batch,train=train,rngseed=randomkey,look=0 if train else p['look'],tapes=not train,stake=p['stake'],actor_cls=BActor,actor_kw=dict(extra=p['extra'],mode=p['mode'],macro=p['version']),skip=bool(p['mode']))
def _gate(m,c,p,dir):
 # One precommitted holdout per named candidate (not new panels for unchanged policies).
 s=Store(Path(os.environ['APPDATA'])/'Balatro',ROOT/'.runtime/ladder_private');n=p['stake'];d=s.stage(n);h=sha(encode(p))
 if d.exists():raise ValueError('Existing formal attempt: do not resample; preserve/explicitly version failed attempts')
 pro=s.start(n,encode(p));write(d/'gate-start.json',dict(candidate_sha256=h,plan='40, >=28 verified; one try per seed; staged progress forbidden unless passing',stake=n))
 previous=set()
 for f in (ROOT/'runs'/'ladder').glob('*/games*.json'):
  previous.update(g['seed'] for g in read(f))
 previous.update(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 assert not previous.intersection(pro['seeds'])
 rs,_=games(m,c,p,pro['seeds'],40)
 assert len(rs)==40 and len(set(r['seed'] for r in rs))==40
 import antezero_sim
 for r in rs:
  assert verdict(r['proof'])==r['win']
  g=antezero_sim.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and bool(g.run_won)==bool(r['win']) and r['proof']['score']==g.chips and g.ante==r['proof']['after_ante']
 report=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rs])
 write(d/'gate-result.json',report);summary=summ(rs);write(dir/'gate-summary.json',summary);print('formal-gate',json.dumps(summary),flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev','gate']);q.add_argument('--p',default='runs/az_formal_01/frozen.json');q.add_argument('--stake',type=int,default=4);q.add_argument('--n',type=int,default=88);q.add_argument('--batch',type=int,default=48);q.add_argument('--rounds',type=int,default=1);q.add_argument('--seed',required=True);q.add_argument('--out',required=True);q.add_argument('--variant',type=int,default=1);q.add_argument('--worlds',type=int,default=3);q.add_argument('--guard',type=int,default=22);q.add_argument('--level',type=int,default=1);q.add_argument('--lr',type=float,default=.05);q.add_argument('--skip',type=int,default=1)
 a=q.parse_args();t=Path(a.p)
 ori=read(t)
 if a.stake>4:
  parent=ROOT/'.runtime/ladder_private'/f'stake-{a.stake-1}'/'frozen'
  assert (parent/'receipt.json').exists() and ((parent/'next/model').read_bytes()==t.read_bytes() or ori.get('parent_sha256')==sha((parent/'next/model').read_bytes())),"preceding double gate not met"
 if a.verb=='gate':
  p=ori;assert a.stake==p['stake'] and p['code_hashes']==signature()
 else:
  if not ('extra' in ori):ori=new_stake(t,a.stake)
  p=mk(ori,a.variant,a.guard,a.worlds,a.level);p['stake']=a.stake;p['mode']=a.skip
  if a.stake!=ori['stake']:p['parent_sha256']=sig(t)
 d=ROOT/'runs/ladder'/a.out;d.mkdir(exist_ok=False,parents=True);write(d/'plan.json',vars(a));write(d/'input.json',p)
 m,c=init()
 if a.verb=='gate':return _gate(m,c,p,d)
 start=time.monotonic();w=np.r_[p['w'],p['extra']].astype(np.float32);initial=w.copy()
 mom=w*0;ssq=w*0;base={};hist=[]
 for idx in range(a.rounds):
  results,trajectories=games(m,c,p,seeds(a.seed,a.n,idx*a.n),a.batch,a.verb=='train',99411+idx)
  r=summ(results);write(d/f'games{idx+1:02}.json',results);hist.append(r);write(d/'history.json',hist);print(a.verb,idx+1,json.dumps(r),f'{time.monotonic()-start:.1f}s',flush=True)
  if a.verb=='train':
   traces=[];values={}
   for trace in trajectories:
    G=0.
    for an,ph,gg,re in reversed(trace):
     G+=re[0]+max(0,1-idx/max(1,a.rounds-1))*sum(re[1:])
     values.setdefault((an,ph),[]).append(G)
     if gg is not None:traces.append((an,ph,gg,G))
   mean={k:float(np.mean(v)) for k,v in values.items()};gradient=np.zeros_like(w)
   for an,ph,dlog,G in traces:gradient+=(G-mean[(an,ph)])*dlog
   gradient/=len(trajectories);gradient-=.35*(w-initial);gradient/=max(1,np.linalg.norm(gradient)/3.)
   mom=.65*mom+.35*gradient;ssq=.94*ssq+.06*gradient**2
   rate=np.full_like(w,a.lr);rate[K:K+96]*=.15
   w=np.clip(w+rate*(mom/(1-.65**(idx+1)))/(np.sqrt(ssq/(1-.94**(idx+1)))+.09),-1.7,1.7)
   p=dict(p,w=w[:K].tolist(),extra=w[K:].tolist(),train_episodes=(idx+1)*a.n,training_stage=a.out)
   write(d/f'candidate{idx+1:02}.json',p)
if __name__=='__main__':main()
