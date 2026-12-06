"""Late-hand paired discard enumeration for less-discard Blue. Rules and frozen weights unmodified.
Writes an ordinary action tape; compatible with the unchanged archive engine, independently replayed."""
import os,sys,subprocess,argparse,time
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.runtime/copyfast/python'))
import numpy as np,torch
from copy_curriculum import OUT,registry,read,write,sig,deploy,seeds,summ,source_unchanged
from ladder_finetune import Specialist,Delta
from ladder_checked import run
import antezero_sim as az
from ladder_store import sha,encode,verdict
class Guard(Specialist):
 def __init__(self,*args,stats,**kw):
  self.stats=stats;super().__init__(*args,**kw)
 def act(self,e,active):
  op,cm,ds,gr=super().act(e,active)
  orig=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),self.p['guard'],self.p['level']),dtype=np.int64)
  deep=np.asarray(e.danger_search(orig[:,0].tolist(),orig[:,1].tolist(),orig[:,2].tolist(),*self.p['odds']),dtype=np.int64)
  self.stats[0]+=int(orig[active,3].sum());self.stats[1]+=int(deep[active,3].sum())
  return deep[:,0].astype(np.int32),deep[:,1].astype(np.uint32),deep[:,2].astype(np.int32),gr
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='BLUE-COPY-DEV-01');q.add_argument('--n',type=int,default=64);q.add_argument('--screen',type=int,default=6);q.add_argument('--confirm',type=int,default=16);q.add_argument('--depth',type=int,default=2)
 a=q.parse_args();out=OUT/a.out;out.mkdir(exist_ok=False);p=read(a.p);stats=[0,0];s,_=registry();n=p['stake'];assert source_unchanged() and p['parent_sha256']==sig(s.stage(n-1)/'frozen/model')
 if a.verb=='dev':p=dict(p,odds=[a.screen,a.confirm,a.depth],odds_code=sig(__file__),odds_src=sig(ROOT/'odds_guard.rs'),planning_binary=sig(az.__file__))
 assert p['odds_code']==sig(__file__) and p['odds_src']==sig(ROOT/'odds_guard.rs') and p['planning_binary']==sig(az.__file__)
 write(out/'candidate.json',p);m,c=deploy(p);net=Delta();net.restore(p['delta']);net.eval();h=sha(encode(p));st=s.stage(n)
 if a.verb=='gate':
  if st.exists():
   old=read(st/'protocol.json')['candidate_sha256'];assert old!=h;s.retire_failed(n,old)
  prot=s.start(n,encode(p));ls=prot['seeds'];used=set()
  for root in (ROOT/'runs/ladder',OUT):
   for f in root.glob('*/games*.json'):used.update(x['seed'] for x in read(f))
   for f in root.glob('*/cases.json'):used.update(x.get('train_seed',x.get('training_seed')) for x in read(f))
  for root in (s.lab,ROOT/'.runtime/ladder_private'):
   for f in root.rglob('protocol.json'):
    if f!=st/'protocol.json':used.update(read(f)['seeds'])
  assert len(ls)==len(set(ls))==40 and not used.intersection(ls)
  write(st/'gate-start.json',dict(h=h,n=40,min=24))
 else:ls=seeds(a.tag,a.n)
 write(out/'plan.json',dict(seeds=ls,sha=h));t=time.monotonic()
 rows,_=run(m,c,ls,p['w'],0,1,min(64,len(ls)),False,0,p['look'],True,stake=n,actor_cls=Guard,actor_kw=dict(config=p,net=net,stats=stats),skip=True)
 write(out/'games01.json',rows);outcome=summ(rows);outcome['search_changes']=stats;write(out/'summary.json',outcome);print(a.verb,outcome,'sec',time.monotonic()-t,flush=True)
 if a.verb=='gate':
  # Brand new interpreter intentionally imports the old, unchanged simulator binary for verification.
  code="from az_campaign import read,az,sig;from ladder_store import verdict;import sys;p=read(sys.argv[1]);assert sig(az.__file__)==p['engine'];rows=read(sys.argv[2]);assert len(rows)==len(set(r['seed'] for r in rows))==40\\nfor r in rows:\\n g=az.Game(r['seed'],'b_plasma',p['stake'],False)\\n for ac in r['tape']:g.step(ac)\\n assert g.is_terminal() and g.run_won==bool(verdict(r['proof']))==bool(r['win']) and g.chips==r['proof']['score'] and g.ante==r['proof']['after_ante']"
  subprocess.run([sys.executable,'-c',code.replace('\\\\n','\\n').replace('\\n','\n'),str(out/'candidate.json'),str(out/'games01.json')],check=True)
  report=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rows]);write(st/'gate-result.json',report);write(out/'gate.json',report);print('FORMAL',s.gate_count(n,h),'/40',flush=True)
if __name__=='__main__':main()
