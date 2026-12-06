"""One-step, paired belief-state improvement for close shop/pack choices.
No true RNG rollout: canonical resample_hidden is called BEFORE evaluating alternatives.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from antezero_agent.critic import Critic
from antezero_agent.model import Obs

MACRO={5,6,7,8,9,10,11,12,13,15,16}
class Look:
 def __init__(self,m,ck,worlds):
  self.critic=Critic(m.cfg,ck['critic'].get('fx'));self.critic.load_state_dict(ck['critic']);self.critic.eval()
  self.pool=ThreadPoolExecutor(max_workers=4);self.n=min(4,worlds);self.replaced=0;self.examined=0
 def close(self):self.pool.shutdown()
 def worth(self,ds):
  T=max(int(d['n_tokens']) for d in ds);L=len(ds)
  def arr(k,dtype):
   return torch.tensor(np.stack([d[k][:T] if k in ('tok_i','tok_f') else d[k] for d in ds]),dtype=dtype)
  zz=torch.empty(0,dtype=torch.long)
  o=Obs(arr('tok_i',torch.long),arr('tok_f',torch.float32),arr('glob_i',torch.long),arr('glob_f',torch.float32),zz,zz,zz,arr('n_tokens',torch.long),zz)
  x=self.critic._cls(o);wp=self.critic.w_head(x).flatten().sigmoid();v=(self.critic.v_head(x).softmax(-1)*self.critic.centers).sum(-1)
  # The checkpoint maintained its categorical value head during training.
  return (.55*wp+.45*v).numpy()
 def __call__(self,e,idx,o,L,local):
  rows=[];groups=[]
  for r,i in enumerate(idx):
   stepkind=int(o.ops[r,local[r],0])
   if stepkind not in MACRO or o.glob_f[r,0]<.13 or o.glob_i[r,0].item() not in (2,3):continue
   if int(o.ops[r,local[r],3])>0 or int(o.ops[r,local[r],6])>0:continue
   alt=[]
   for j in np.argsort(-L[r,:int(o.n_ops[r])],kind='stable'):
    kind=int(o.ops[r,j,0])
    if kind not in MACRO or int(o.ops[r,j,3])>0 or int(o.ops[r,j,6])>0:continue
    if L[r,local[r]]-L[r,j]>3.1:break
    alt.append(int(j))
    if len(alt)>=3:break
   if len(alt)<2:continue
   g=e.game(int(i));acts=[g.factored_to_code(j,0,0,0) for j in alt]
   if None in acts:continue
   group=len(groups);groups.append((r,alt))
   # World tags depend only on observable round, money, hand size, number of actions.
   salt=f"MACRO{g.round}m{int(g.dollars)}o{int(o.n_ops[r])}"
   for k in range(self.n):
    shell=g.clone();shell.resample_hidden(f'{salt}w{k}')
    for ai,code in enumerate(acts):rows.append((group,k,ai,shell.clone(),code))
  if not rows:return local
  def build(x):
   group,k,j,g,code=x
   try:g.step(code)
   except RuntimeError:return group,k,j,-1.,None
   if g.is_terminal():return group,k,j,float(g.run_won),None
   return group,k,j,0.,g.encode(0,False,True,False)
  nexts=list(self.pool.map(build,rows));values=np.full((len(groups),self.n,3),np.nan,np.float64)
  obs=[];add=[]
  for g,k,j,val,d in nexts:
   if d is None:values[g,k,j]=val
   else:add.append((g,k,j));obs.append(d)
  if obs:
   vals=np.concatenate([self.worth(obs[i:i+96]) for i in range(0,len(obs),96)])
   for id,v in zip(add,vals):values[id]=v
  for g,(r,alt) in enumerate(groups):
   self.examined+=1;val=values[g,:,:len(alt)];df=val-val[:,0,None]
   # Conservative improvement; uncertain estimates must repay their uncertainty and policy prior.
   calc=df.mean(axis=0)-.40*df.std(axis=0)/max(1,self.n**.5)-.012*(L[r,alt[0]]-L[r,alt])
   k=int(calc.argmax())
   if k and calc[k]>.030:local[r]=alt[k];self.replaced+=1
  return local
