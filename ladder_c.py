"""Experiment C: the trained op-head plus neural rollout search on near-death hands.
Uses the same normal-game gates, not a curriculum score and not an oracle over the live deck."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,sys,json,time,shutil
import numpy as np, torch
from pathlib import Path
from az_campaign import ROOT,read,write,sig,seeds,summ,K,SHA,WEIGHTS
from ladder_b import BActor,init,mk
from ladder_sim import run
from ladder_tree import Teacher
from ladder_store import Store,sha,encode,verdict
import antezero_sim as az
FILES=('ladder_c.py','ladder_b.py','ladder_sim.py','ladder_policy.py','ladder_tree.py','ladder_ov.py','ladder_search.py','az_campaign.py','az_look.py','az_tape.py')
def ident():return {f:sig(ROOT/f) for f in FILES}
class TreeActor(BActor):
 def __init__(self,w,model,train,rng,look=0,*,cfg,params,**kw):
  super().__init__(w,model,train,rng,look=look,**kw)
  self.tc=params;self.ts=Teacher(model,cfg,'cpu',gate=params['screen'],final=params['check'],keep=params['keep'],samples=0,min_ante=params['min_ante'],threads=5,chunk=96,cap=250)
  self.ts.changes=0
 @torch.inference_mode()
 def act(self,e,active):
  op,cm,de,gr=super().act(e,active)
  if not self.train:op,cm,de=self.ts.realloc(e,active,op,cm,de,self.tc)
  return op,cm,de,gr
 def __del__(self):
  if hasattr(self,'ts'):self.ts.pool.shutdown()
def build(parent,stake):
 p=read(parent)
 if stake>4:
  previous=ROOT/'.runtime/ladder_private'/f'stake-{stake-1}'/'frozen'
  assert (previous/'receipt.json').is_file() and ((previous/'next/model').read_bytes()==Path(parent).read_bytes() or p.get('parent_sha256')==sha((previous/'next/model').read_bytes()))
 assert p['stake']==stake or p['stake']+1==stake
 return dict(p,stake=stake,algorithm='ladderC',code_hashes=ident(),tree={'screen':4,'check':10,'keep':2,'min_ante':2,'risk':.86},guard=0,version=1,look=2,parent_sha256=p.get('parent_sha256') if stake==p['stake'] else sig(parent))
def go(m,c,p,ss,batch,train=False,rs=1):
 return run(m,c,ss,p['w'],p['guard'] if not train else 6,p['level'],batch,train,rs,p['look'] if not train else 0,not train,
            stake=p['stake'],actor_cls=TreeActor,actor_kw={'cfg':c,'params':p['tree'],'extra':p['extra'],'mode':p['mode'],'macro':p['version']},skip=bool(p['mode']))
def gate(m,c,p,out):
 import ladder_b
 # Pin model AND search code before generating a fresh panel, never test the same weights repeatedly.
 s=Store(Path(os.environ['APPDATA'])/'Balatro',ROOT/'.runtime/ladder_private');n=p['stake'];d=s.stage(n);assert not d.exists()
 h=sha(encode(p));pro=s.start(n,encode(p));write(d/'gate-start.json',dict(stake=n,h=h,n=40))
 trained=set(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 for f in (ROOT/'runs/ladder').glob('*/games*.json'):trained.update(r['seed'] for r in read(f))
 assert not set(pro['seeds'])&trained
 rows,_=go(m,c,p,pro['seeds'],40)
 assert len(rows)==len({r['seed'] for r in rows})==40
 for r in rows:
  g=az.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and int(g.run_won)==verdict(r['proof'])==r['win'] and g.chips==r['proof']['score']
 rep=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rows]);write(d/'gate-result.json',rep);write(out/'gate-summary.json',summ(rows));print('formal',summ(rows),flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('kind',choices=['config','dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--n',type=int,default=40);q.add_argument('--batch',type=int,default=32);q.add_argument('--stake',type=int,default=4);q.add_argument('--seed',default='L4-DEV-FIXED-01');q.add_argument('--check',type=int,default=10);q.add_argument('--screen',type=int,default=4);q.add_argument('--risk',type=float,default=.86);a=q.parse_args()
 out=ROOT/'runs/ladder'/a.out;out.mkdir(exist_ok=False,parents=True)
 p=read(a.p) if a.kind=='gate' else build(a.p,a.stake)
 if a.kind!='gate':p['tree'].update(screen=a.screen,check=a.check,risk=a.risk)
 assert p['code_hashes']==ident();write(out/'candidate.json',p)
 if a.kind=='config':return
 m,c=init()
 if a.kind=='gate':return gate(m,c,p,out)
 ss=seeds(a.seed,a.n);t=time.monotonic();rr,_=go(m,c,p,ss,a.batch)
 write(out/'games01.json',rr);write(out/'summary.json',summ(rr));print(summ(rr),'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
