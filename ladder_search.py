"""GPU-encoded public counterfactual control for the ladder. True games are never stepped to see their future."""
import numpy as np, torch
from az_look import Look
from ladder_ov import OVEncoder
from antezero_agent.round_search import to_code
from antezero_agent.model import Obs
FIELDS={'tok_i':torch.long,'tok_f':torch.float32,'glob_i':torch.long,'glob_f':torch.float32,'ops':torch.long,'ops_f':torch.float32,'n_ops':torch.long,'n_tokens':torch.long,'n_hand':torch.long}
def stack(ds):
 T=max(int(d['n_tokens']) for d in ds);O=max(int(d['n_ops']) for d in ds)
 return Obs(**{k:torch.as_tensor(np.stack([d[k][:T] if k.startswith('tok_') else d[k][:O] if k in ('ops','ops_f') else d[k] for d in ds]),dtype=t) for k,t in FIELDS.items()})
def greedy_actions(m,obs):
 o=stack(obs);N=o.tok_i.shape[1];O=o.ops.shape[1]
 cls,tok,oe,l=m.encode(o,T=N,O=O)
 op=l.argmax(-1);ar=torch.arange(len(op));row=o.ops[ar,op];oa=oe[ar,op];seq=torch.full((len(op),5),-1,dtype=torch.long)
 cm=torch.zeros(len(op),dtype=torch.long);dst=torch.zeros_like(cm)
 sep=(row[:,3]>0)&(row[:,4]!=row[:,5])
 if sep.any():
  t=torch.where(sep)[0];mask,sq,*_=m._card_steps(cls[t],tok[t],oa[t],row[t],o.n_hand[t],lambda step,lg,ma:lg.argmax(-1))
  cm[t]=mask;seq[t]=sq
 t=torch.where(row[:,6]>0)[0]
 if len(t):
  ll,_,_=m._dest_logits(cls[t],tok[t],oa[t],o.ops_f[ar,op,6][t],row[t],seq[t]);dst[t]=ll.argmax(-1)
 return list(zip(op.tolist(),cm.tolist(),dst.tolist()))
def code(g,d,j,mask,dest):
 k=int(d['_k'])
 if j<k:return 'play '+str(int(d['ops'][j,4]) & 0xffffffff)
 return g.factored_to_code(j-k,mask & 0xffffffff,dest,0)
def enc(g,K):
 d=g.encode(K,False,True,False);d['_k']=int((d['ops'][:d['n_ops'],0]==21).sum()) if K else 0;return d
class BeliefLook(Look):
 def __init__(self,m,ck,worlds,version):
  super().__init__(m,ck,worlds)
  self.critic.encoder=OVEncoder(self.critic.encoder,'a020v')
  self.pl=m;self.n=worlds;self.version=version
 def __call__(self,e,idx,o,L,local):
  if self.version==0:return super().__call__(e,idx,o,L,local)
  rows=[];groups=[]; macro={5,6,7,8,9,10,11,12,13,15,16}
  for row,ei in enumerate(idx):
   n=int(o.n_ops[row]);ops=o.ops[row,:n].numpy();kinds=ops[:,0];ui=int(local[row]);phase=int(o.glob_i[row,0]);kind=kinds[ui];an=float(o.glob_f[row,0])*8
   if phase not in (2,3) or kind not in macro or ops[ui,3]>0 or ops[ui,6]>0:continue
   # For decisions that are unambiguous under the policy, leave compute for actual dilemmas.
   if n<2:continue
   ordered=np.argsort(-L[row,:n],kind='stable')
   alt=[j for j in ordered if kinds[j] in macro and ops[j,3]==0 and ops[j,6]==0 and L[row,ui]-L[row,j] < (4.2 if an>=3 else 3.8)][:4]
   if len(alt)<2:continue
   g=e.game(int(ei));acts=[g.factored_to_code(int(j),0,0,0) for j in alt]
   if None in acts:continue
   ix=len(groups);groups.append((row,alt));self.examined+=1
   for k in range(self.n):
    w=g.clone();w.resample_hidden(f'LB:{int(an)}:{g.round}:{int(g.dollars)}:{n}:{k}')
    for a,ac in enumerate(acts):rows.append((ix,k,a,w.clone(),ac))
  if not rows:return local
  def branch(x):
   i,k,a,g,ac=x
   try:g.step(ac)
   except (ValueError,RuntimeError):return i,k,a,g,None,-1.
   if g.is_terminal():return i,k,a,g,None,float(g.run_won)
   return i,k,a,g,enc(g,0),0.
  current=list(self.pool.map(branch,rows));values=np.full((len(groups),self.n,4),np.nan)
  def val_next(c):
   obs=[];index=[]
   for i,k,a,g,d,x in c:
    if d is None:values[i,k,a]=x
    else:obs.append(d);index.append((i,k,a))
   for j in range(0,len(obs),96):
    pred=self.worth(obs[j:j+96])
    for ix,p in zip(index[j:j+96],pred):values[ix]=p
  val_next(current);v1=values.copy()
  # Evaluate the state after the NEXT actual policy decision as well; avoids
  # grading "open pack" by a different phase baseline than "buy outright".
  def calc_d(entry):
   i,k,a,g,d,x=entry
   return (enc(g,5) if d is not None and g.phase=='round' else d)
  ds=list(self.pool.map(calc_d,current));active=[j for j,d in enumerate(ds) if d is not None]
  choices={}
  for j in range(0,len(active),96):
   group=active[j:j+96]
   for ix,act in zip(group,greedy_actions(self.pl,[ds[t] for t in group])):choices[ix]=act
  def follow(en):
   ix,entry=en;i,k,a,g,d,x=entry
   if d is None:return entry
   c=code(g,ds[ix],*choices[ix])
   if c is None:return i,k,a,g,None,-1.
   return branch((i,k,a,g,c))
  val_next(list(self.pool.map(follow,enumerate(current))))
  values=.30*v1+.70*values
  for i,(row,alt) in enumerate(groups):
   n=len(alt);v=values[i,:,:n];df=v-v[:,0,None];gap=L[row,alt[0]]-L[row,alt]
   merit=df.mean(0)-.28*df.std(0)/self.n**.5-.010*gap
   j=int(merit.argmax())
   if j and merit[j]>.020:local[row]=alt[j];self.replaced+=1
  return local
