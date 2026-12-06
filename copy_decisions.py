"""Fit causal, public-state estimates of skipping vs playing, or rerolling vs banking.
For each training state, compare both actions in matched independently drawn worlds all the way
to a validated terminal result. Never fit on an evaluation panel or look at the current real seed.
"""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
FAST=ROOT/'.runtime/copyfast/python'
if len(sys.argv)>1 and sys.argv[1]=='train':sys.path.insert(0,str(FAST))
import torch,numpy as np,random,time,hashlib,argparse
from collections import Counter
from az_campaign import make_env,az,seeds,read,write,sig,summ
from ladder_finetune import deploy,Delta,Specialist
from ladder_policy import NetAdapter
from ladder_checked import run
from ladder_disable import disabled_proof
from copy_curriculum import OUT,registry,source_unchanged,src_key,checked
from ladder_store import sha,encode,verdict
def env(c,n,stake):
 return make_env(c,num_envs=n,seed=875192,backs=['b_plasma'],stakes=[stake],endless=False,max_ante=8,threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
def feat(phase,tag,isc,gi,f,ts):
 a=f[0];money=f[7];j=f[11];boss=f[156];nxt=f[159]
 def clamp(x):return np.clip(x,-2.,2.)
 z=np.array([1.,a,a*a,clamp(money-.8),clamp(money-1.5),j-.7,clamp(1-boss),clamp(1-nxt),f[157]-.5,f[160]-.5,
             float(isc),float(f[15]>0),clamp(f[14]-1),float(tag in (4,5,6,13,17,21)),float(tag in (7,14,15,20,22,24)),float(tag in (13,21,4,17)),
             float(a<.32),float(a>.70),float(money>.85),float(j>.81)],np.float32)
 if phase==2:return np.r_[z,z[1:10]*clamp(1-nxt),z[1:10]*clamp(money-.5),np.zeros(51,np.float32)].astype(np.float32)
 one=np.eye(25,dtype=np.float32)[tag]
 return np.r_[z,one*.9,one*(1-a)*.55,one[:19]*clamp(money-.75)*.35].astype(np.float32)
def root_case(d,i):
 ph=int(d.glob_i[i,0]);f=d.glob_f[i];N=int(d.n_ops[i]);k=d.ops[i,:N,0];ji=(d.tok_i[i,:d.n_tokens[i],0]==9).nonzero()[0];second=len(ji)>1 and d.tok_f[i,ji[1],2]>.5
 if ph==0 and 1 in k and 0 in k:
  tag=int(d.glob_i[i,6 if second else 5]);return ph,tag,feat(ph,tag,second,d.glob_i[i],f,None),int(np.flatnonzero(k==0)[0]),int(np.flatnonzero(k==1)[0])
 if ph==2 and 12 in k and 13 in k and f[33]>.5 and f[7]>.21:
  return ph,0,feat(ph,0,0,d.glob_i[i],f,None),int(np.flatnonzero(k==13)[0]),int(np.flatnonzero(k==12)[0])
 return None
def actor(m,p):
 net=Delta();net.restore(p['delta']);net.eval();return Specialist(p['w'],m,False,np.random.default_rng(1),0,config=p,net=net)
def collect(m,c,p,ns,tag,rng):
 B=64;e=env(c,B,p['stake']);starting=seeds(tag,2100);pos=B;e.set_seeds(list(range(B)),starting[:B]);ids=list(range(B));active=np.ones(B,bool);a=actor(m,p)
 samples=[];used=set();cc=Counter();meta=[]
 for t in range(6000):
  op,cm,ds,_=a.act(e,active)
  for i in range(B):
   if len(samples)>=ns:break
   ph=int(e.glob_i[i,0]);roundno=round(float(e.glob_f[i,1])*24);an=round(float(e.glob_f[i,0])*8);stype=0 if an<=2 else 1 if an<=5 else 2
   if ph not in (0,2) or (ids[i],ph,an) in used or cc[ph]>=ns*.55 or cc[ph,stype]>=ns*.25 or rng.random()>(.19 if ph==0 else .09):continue
   v=root_case(e,i)
   if not v:continue
   phase,skiptag,x,j0,j1=v
   if op[i] not in (j0,j1):continue
   g=e.game(i);cs=['select','skip'] if ph==0 else ['end_shop','reroll']
   samples.append((g,x,cs,ph));meta.append(dict(train_seed=starting[ids[i]],ante=an,round=roundno,phase=ph,tag=skiptag))
   used.add((ids[i],ph,an));cc[ph]+=1;cc[ph,stype]+=1
  if len(samples)>=ns:break
  _,done,_=e.step(op,cm,ds);e.pop_episodes();ix=np.where(done)[0].tolist()
  if ix:
   e.set_seeds(ix,starting[pos:pos+len(ix)])
   for k,j in enumerate(ix):ids[j]=pos+k
   pos+=len(ix)
 assert len(samples)==ns and e.invalid_actions()==0
 print('training cases',len(samples),'independent training trajectories',pos,'categories',dict(cc),flush=True);return samples,meta
def continuation(m,c,p,jobs):
 e=env(c,len(jobs),p['stake']);e.install_worlds([g for *_,g in jobs]);active=np.ones(len(jobs),bool);a=actor(m,p);res={}
 for st in range(1150):
  if not active.any():break
  op,cm,ds,_=a.act(e,active)
  v=np.asarray(e.guard_moves(op.tolist(),cm.tolist(),ds.tolist(),4,2));op=v[:,0].astype(np.int32);cm=v[:,1].astype(np.uint32);ds=v[:,2].astype(np.int32)
  audit={i:e.game(int(i)) for i in np.flatnonzero(active&(e.glob_f[:,0]==1)&(e.glob_f[:,29]>.5)&(e.ops[np.arange(len(op)),op,0]==6))}
  acts={i:'sell_joker '+str(int(e.ops[i,op[i],7])) for i in audit}
  _,done,tr=e.step(op,cm,ds);es={z[0]:z for z in e.pop_episodes()};q=e.audit_last()
  for i in np.flatnonzero(active&done):
   x=q[i];idx,k,opt,g=jobs[i];win=bool(x[9]);valid=bool(x[0]==8 and x[1]==1 and x[2] and x[5]>8 and x[6]==4 and x[10] and x[12] and x[13]==x[14]+1 and (x[7]>=x[3] or x[11] and x[7]>=x[3]*.25))
   if win and not valid and i in audit:valid=bool(disabled_proof(audit[i],acts[i]))
   assert valid==win==bool(es[i][5]) and not tr[i] and not es[i][9] and not es[i][10]
   res[idx,k,opt]=float(win)+.012*max(0,min(7,int(x[0])));active[i]=False
 assert not active.any() and e.invalid_actions()==0;return res
def fit(samples,ys,rng,reg=5.):
 coef={};stats={}
 for ph in (0,2):
  ix=[i for i,s in enumerate(samples) if s[-1]==ph];rng.shuffle(ix)
  X=np.stack([samples[j][1] for j in ix]).astype(np.float64);y=np.array([ys[j] for j in ix]);nt=round(len(ix)*.80)
  def fitn(n):
   xx=X[:n];yy=y[:n];scale=np.clip(xx.std(0),.25,5);scale[0]=1.;M=xx/scale
   return np.linalg.solve(M.T@M+reg*np.eye(xx.shape[1]),M.T@yy)/scale
  est=fitn(nt);pred=X[nt:]@est;yy=y[nt:];use=np.abs(yy)>.06
  stats[str(ph)]=dict(n=len(ix),held=len(yy),informative=int(use.sum()),held_sign=float((np.sign(pred[use])==np.sign(yy[use])).mean()) if use.any() else None,mean_effect=float(y.mean()))
  coef[str(ph)]=fitn(len(ix)).tolist()
 return coef,stats
class Advisory(Specialist):
 def act(self,e,active):
  op,cm,ds,gr=super().act(e,active)
  for i in np.flatnonzero(active):
   v=root_case(e,i)
   if not v:continue
   phase,_,x,j0,j1=v
   if op[i] not in (j0,j1):continue
   adv=x@np.array(self.p['causal'][str(phase)])
   edge=self.p['threshold']*(1. if phase==0 else 1.15)
   if adv>edge and op[i]!=j1:op[i],cm[i],ds[i]=j1,0,0
   elif adv< -edge and op[i]!=j0:op[i],cm[i],ds[i]=j0,0,0
  return op,cm,ds,gr
def play(m,c,p,panel,batch):
 n=Delta();n.restore(p['delta']);n.eval()
 return run(m,c,panel,p['w'],p['guard'],1,batch,False,1,p['look'],True,stake=p['stake'],actor_cls=Advisory,actor_kw=dict(config=p,net=n),skip=True)[0]
def gate(s,n,p,m,c,d):
 orig=s.stage(n);h=sha(encode(p))
 if orig.exists():
  old=read(orig/'protocol.json')['candidate_sha256'];assert old!=h;s.retire_failed(n,old)
 pt=s.start(n,encode(p));panel=pt['seeds'];used=set()
 for base in (OUT,ROOT/'runs/ladder'):
  for f in base.glob('*/games*.json'):used.update(r['seed'] for r in read(f))
  for f in base.glob('*/cases.json'):used.update(r.get('train_seed',r.get('training_seed')) for r in read(f))
 for src in (s.lab,ROOT/'.runtime/ladder_private'):
  for f in src.rglob('protocol.json'):
   if f!=orig/'protocol.json':used.update(read(f)['seeds'])
 assert len(set(panel))==40 and not used.intersection(panel)
 write(orig/'gate-start.json',dict(candidate=h,seeds=40,minimum=24,fresh=True));rr=play(m,c,p,panel,40);assert len(rr)==40 and {r['seed'] for r in rr}==set(panel)
 for r in rr:
  g=az.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and g.run_won==bool(verdict(r['proof']))==bool(r['win']) and g.chips==r['proof']['score'] and g.ante==r['proof']['after_ante']
 rep=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rr])
 write(orig/'gate-result.json',rep);write(d/'gate.json',rep);write(d/'summary.json',summ(rr));print('GATE',s.gate_count(n,h),'/40',flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--stake',type=int,default=5);q.add_argument('--tag',default='BLUE-COPY-DEV-01');q.add_argument('--n',type=int,default=64);q.add_argument('--cases',type=int,default=512);q.add_argument('--worlds',type=int,default=3);q.add_argument('--batch',type=int,default=96)
 a=q.parse_args();p=read(a.p);s,_=registry();assert source_unchanged() and p['parent_sha256']==sig(s.stage(a.stake-1)/'frozen/model') and p['stake']==a.stake
 d=OUT/a.out;d.mkdir(exist_ok=False);m,c=deploy(p);st=time.monotonic()
 if a.verb=='train':
  assert Path(az.__file__).parent==FAST and hasattr(az.VecEnv,'install_worlds')
  write(d/'plan.json',dict(p=sig(a.p),tag=a.tag,n=a.cases,worlds=a.worlds,train_only=True))
  rng=np.random.default_rng(493150+a.stake);samples,meta=collect(m,c,p,a.cases,a.tag,rng);write(d/'cases.json',meta);jobs=[];res={}
  for j,(g,x,acts,ph) in enumerate(samples):
   for k in range(a.worlds):
    w=g.clone();w.resample_hidden(hashlib.blake2s(f'{a.tag}:{j}:{k}'.encode(),digest_size=4).hexdigest().upper())
    for b,ac in enumerate(acts):
     z=w.clone();z.step(ac);jobs.append((j,k,b,z))
    if len(jobs)>=a.batch:
     res.update(continuation(m,c,p,jobs));jobs=[]
     if len(res)%(4*a.batch)==0:print('paired branches',len(res),'seconds',round(time.monotonic()-st,1),flush=True)
  if jobs:res.update(continuation(m,c,p,jobs))
  ys=[float(np.mean([res[j,k,1]-res[j,k,0] for k in range(a.worlds)])) for j in range(a.cases)]
  coef,stats=fit(samples,ys,rng);p=dict(p,causal=coef,threshold=.060,causal_hash=sig(__file__),causal_training=dict(cases=a.cases,worlds=a.worlds,continuations=len(res),run=a.out))
  write(d/'candidate.json',p);write(d/'effects.json',ys);write(d/'summary.json',stats);print(stats,'seconds',round(time.monotonic()-st,1),flush=True);return
 assert p['causal_hash']==sig(__file__) and p['engine']==sig(az.__file__);checked(s,a.stake,p)
 if a.verb=='gate':return gate(s,a.stake,p,m,c,d)
 panel=seeds(a.tag,a.n);write(d/'plan.json',dict(h=sha(encode(p)),tag=a.tag,seeds=panel));rr=play(m,c,p,panel,a.batch);write(d/'games01.json',rr);write(d/'summary.json',summ(rr));print(summ(rr),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':main()
