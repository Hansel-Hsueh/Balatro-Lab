"""Risk-gated Monte Carlo policy improvement, with shared worlds and a disjoint recheck.
Only the first live action is ever applied; all search trees run in independent determinizations.
"""
from collections import Counter
import numpy as np,torch
from antezero_agent.round_search import RoundSearch,stack,_tally
from ladder_search import greedy_actions,code
def flat(e,i):
 T=int(e.n_tokens[i]);N=int(e.n_ops[i])
 d={k:np.asarray(getattr(e,k))[i] for k in ('n_tokens','n_ops','n_hand','glob_i','glob_f')}
 for k in ('tok_i','tok_f'):d[k]=np.asarray(getattr(e,k))[i,:T]
 for k in ('ops','ops_f'):d[k]=np.asarray(getattr(e,k))[i,:N]
 d['_k']=int(np.count_nonzero(d['ops'][:,0]==21))
 return d
def decode_root(d,action,op0=0,mask0=0,dest0=0):
 ops=d['ops'];p=action.split();kind=p[0]
 if kind in ('play','discard'):
  mask=int(p[1])
  if kind=='play':
   for j in range(d['_k']):
    if int(ops[j,5]) & 0xffffffff==mask:return j,0,0
  j=np.flatnonzero(ops[:,0]==(3 if kind=='play' else 4))
  if len(j):return int(j[0]),mask,0
 elif kind=='move_joker':
  src,to=map(int,p[1:]);j=np.flatnonzero((ops[:,0]==17)&(ops[:,7]==src))
  if len(j):return int(j[0]),0,to
 elif kind in ('sort','move_hand'):
  if kind=='sort':
   ids=np.flatnonzero(ops[:,0]==18+int(p[1]))
   if len(ids):return int(ids[0]),0,0
  else:
   ids=np.flatnonzero(ops[:,0]==20)
   if len(ids):return int(ids[0]),1<<int(p[1]),int(p[2])
 return int(op0),int(mask0),int(dest0)
class Teacher(RoundSearch):
 def _greedy(self,rows,results):
  for start in range(0,len(rows),self.chunk):
   ch=rows[start:start+self.chunk];ds=self._encode([g for _,g,_ in ch])
   # policy-only inference: fixed scored ops do not need a five-step card pointer
   actions=greedy_actions(self.model,ds)
   self._post(ch,ds,[(*ac,[]) for ac in actions],results)
 def decide_small(self,g,d,base,tag):
  # Screen original policy on independent rollout worlds.
  world=self.worlds(g,self.gate,'SCREN'+tag)
  first,ok=self.branch(world,[base])
  if not ok:return base
  before=(yield from self.rollout(first,'risk'))
  b0=sum(x[0] for x in before)
  if b0==self.gate:return base
  options={base}
  for k in range(min(d['_k'],5)):options.add('play '+str(int(d['ops'][k,5])&0xffffffff))
  hs=int(d['n_hand']);t=d['tok_i'][:hs];f=d['tok_f'][:hs];forced=0
  dd=d['ops'][d['ops'][:,0]==4]
  if len(dd):
   forced=int(dd[0,5])&0xffffffff
   # Counterfactual discards: keep a made scoring kernel, near-flush/straight or bonuses.
   holds=[0]+[int(d['ops'][k,5]) for k in range(min(3,d['_k']))]
   rr=t[:,3];ss=t[:,2]
   for v in set(rr)-{0}:
    ix=np.flatnonzero(rr==v)
    if len(ix)>1:holds.append(sum(1<<int(i) for i in ix))
   for v in set(ss)-{0}:
    ix=np.flatnonzero(ss==v)
    if len(ix)>=3:holds.append(sum(1<<int(i) for i in ix))
   for seq in [(14,2,3,4,5),*(range(i,i+5) for i in range(2,11))]:
    ix=[np.flatnonzero(rr==v)[0] for v in seq if np.any(rr==v)]
    if len(ix)>=4:holds.append(sum(1<<int(i) for i in ix))
   ords=np.argsort(rr.astype(float)+15*(t[:,6]>0)+8*(t[:,4]>0))
   for hold in holds:
    mm=forced
    for ix in ords:
     if mm.bit_count()<5 and not hold&(1<<int(ix)):mm|=1<<int(ix)
    if mm:options.add('discard '+str(mm))
  if len(options)<2:return base
  others=sorted(options-{base})
  worlds,legal=self.branch(world,others)
  if not legal:return base
  passed=(yield from self.rollout(worlds,'screen'))
  vals=_tally(legal,passed,self.gate)
  top=sorted((k for k in legal if vals[k][0]>=max(1,b0)),key=lambda k:(-vals[k][0],-vals[k][1]))[:self.keep]
  if not top:return base
  codes=[base]+top;ww=self.worlds(g,self.final,'VALID'+tag);ws,ok=self.branch(ww,codes)
  if base not in ok or len(ok)<2:return base
  final=yield from self.rollout(ws,'recheck')
  vals=_tally(ok,final,self.final)
  b=max(ok,key=lambda k:(vals[k][0],k==base,vals[k][1]))
  return b if vals[b][0]>vals[base][0] else base
 def realloc(self,e,actives,ops,card,dest,config):
  gens=[];self.iteration=getattr(self,'iteration',0)+1
  def job(i,g,d,baseline,tag):
   a=yield from self.decide_small(g,d,baseline,tag);return i,d,baseline,a
  for i0 in np.flatnonzero(actives):
   i=int(i0);kind=e.ops[i,ops[i],0]
   if e.glob_i[i,0]!=1 or kind not in (3,4,21) or e.glob_f[i,0]*8<config['min_ante']:continue
   d=flat(e,i);k=d['_k']
   if not k:continue
   hands=d['glob_f'][5]*5;frac=d['ops_f'][0,1]
   if float(d['ops_f'][0,2])>.88 or hands*frac>config['risk']:continue
   g=e.game(i);baseline=code(g,d,int(ops[i]),int(card[i]),int(dest[i]))
   # No game index, run seed, or RNG dependencies.
   tag=f"B{g.round}H{round(float(d['glob_f'][21])*4)}D{round(float(d['glob_f'][22])*4)}A{g.ante}"
   gens.append(job(i,g,d,baseline,tag))
  if gens:
   for i,d,b,a in self.run(gens):
    if b!=a:
     ops[i],card[i],dest[i]=decode_root(d,a,ops[i],card[i],dest[i]);self.changes+=1
  return ops,card,dest
