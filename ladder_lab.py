"""Evaluation/qualification front-end for learned low-rank policy plus optional paired purchases.
Does not enter native game. Never reruns an unchanged candidate's 40-seed formal panel.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,argparse,time
import numpy as np,torch
from ladder_finetune import Specialist,Delta,ROOT,read,write,sha,encode,sig,az,deploy,seeds,summ,stamp
from ladder_checked import run
from ladder_trade import TradePlanner
from ladder_store import Store,verdict
def law():return {**stamp(),**{f:sig(ROOT/f) for f in ('ladder_lab.py','ladder_trade.py')}}
class Combined:
 def __init__(self,base,model,p,log):
  self.base=base;self.tr=TradePlanner(model,base,p['trade']);self.log=log
 def __call__(self,e,idx,o,L,local):
  local=self.base(e,idx,o,L,local) if self.base is not None else local
  return self.tr.override(e,idx,o,L,local)
 @property
 def examined(self):return self.base.examined if self.base else 0
 @property
 def replaced(self):return self.base.replaced if self.base else 0
 def close(self):
  self.log.update(self.tr.report())
  if self.base:self.base.close()
class Merchant(Specialist):
 def __init__(self,*args,trade_log,**kw):
  super().__init__(*args,**kw)
  if self.p.get('trade') is not None:self.look=Combined(self.look,self.base,self.p,trade_log)
def games(m,c,p,panel,bs):
 net=Delta();net.restore(p['delta']);net.eval();log={}
 rows,_=run(m,c,panel,p['w'],p['guard'],1,bs,False,19,p['look'],True,stake=p['stake'],actor_cls=Merchant,actor_kw=dict(config=p,net=net,trade_log=log),skip=True)
 return rows,log
def initcfg(parent,trade=True):
 p=read(parent);model= {k:p[k] for k in ('backbone','w','delta','guard','level','look','market','stake')};model['lowrank']=p.get('lowrank','')
 return dict(model,algorithm='Ladder-Merchant-01',engine=sig(az.__file__),code=law(),trade=({'threshold':.18,'pairs':5,'worlds':2,'critic_weight':.17} if trade else None))
def qualify(p,m,c,out):
 s=Store(Path(os.environ['APPDATA'])/'Balatro',ROOT/'.runtime/ladder_private');n=p['stake'];d=s.stage(n);blob=encode(p);h=sha(blob)
 assert p['code']==law() and p['engine']==sig(az.__file__)
 if d.exists():
  prev=read(d/'protocol.json')['candidate_sha256'];assert prev!=h and s.gate_count(n,prev)<28
  s.retire_failed(n,prev)
 prot=s.start(n,blob);panel=prot['seeds']
 known=set(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 for pn in (ROOT/'runs/ladder').glob('*/games*.json'):known.update(r['seed'] for r in read(pn))
 for pn in s.lab.glob('failed-attempts/*/*/protocol.json'):known.update(read(pn)['seeds'])
 assert len(panel)==len(set(panel))==40 and not known.intersection(panel)
 write(d/'gate-start.json',dict(h=h,method='precommitted once, 40 fresh independent seeds, every action replayed'))
 rows,lt=games(m,c,p,panel,40)
 assert len(rows)==40 and set(r['seed'] for r in rows)==set(panel)
 for r in rows:
  g=az.Game(r['seed'],'b_plasma',n,False);raw=None
  for ac in r['tape']:raw=g;g.step(ac)
  assert g.is_terminal() and bool(g.run_won)==bool(r['win']) and verdict(r['proof'])==r['win'] and g.chips==r['proof']['score'] and g.ante==r['proof']['after_ante']
 report=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rows])
 write(d/'gate-result.json',report);write(out/'gate.json',report);write(out/'summary.json',summ(rows));write(out/'trade-counts.json',lt)
 print('FORMAL',s.gate_count(n,h),'of 40; frozen=False; native not yet played',flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='L4-DEV-FIXED-01');q.add_argument('--n',type=int,default=64);q.add_argument('--batch',type=int,default=64);q.add_argument('--trade',type=int,default=1)
 a=q.parse_args();d=ROOT/'runs/ladder'/a.out;d.mkdir(exist_ok=False,parents=True)
 p=read(a.p) if a.verb=='gate' else initcfg(a.p,bool(a.trade))
 assert p['code']==law() and p['engine']==sig(az.__file__)
 write(d/'model.json',p);m,c=deploy(p)
 if a.verb=='gate':return qualify(p,m,c,d)
 panel=seeds(a.tag,a.n);write(d/'plan.json',dict(h=sha(encode(p)),tag=a.tag,seeds=panel));t=time.monotonic()
 rows,log=games(m,c,p,panel,a.batch);write(d/'games01.json',rows);s=summ(rows);write(d/'summary.json',s);write(d/'trade-counts.json',log);print('DEV',s,'trade',log,'sec',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
