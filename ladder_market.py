"""Evaluate alternatives to leaving a threatened shop at a common horizon: next cleared blind.
Specific purchase and training signals never use the live game's RNG or future draws."""
import numpy as np,torch,math
from az_campaign import az
from ladder_search import BeliefLook,greedy_actions,enc,code
class SurvivalLook(BeliefLook):
 def __init__(self,m,ck,worlds,version):
  super().__init__(m,ck,worlds,version);self.mark={};self.phase_changes=0
 def __call__(self,e,idx,o,L,local):
  group=[];roots=[]
  # Standard one-step look handles packs and routine close decisions; the following is reserved for risk.
  chosen=super().__call__(e,idx,o,L,local.copy()) if self.version>=2 else local.copy()
  for row,slot0 in enumerate(idx):
   n=int(o.n_ops[row]);arr=o.ops[row,:n].numpy();kind=arr[:,0];ui=int(chosen[row]);phase=int(o.glob_i[row,0]);f=o.glob_f[row].numpy()
   if (phase!=2 or kind[ui]!=13 or f[33]<.5 or f[7]*25<7):continue
   # Capacity is a sampled public build feature, not a private peek.
   next_ratio=f[159]; boss_ratio=f[156]; an=round(f[0]*8);balance=f[7]*25.
   if next_ratio>1.12 and boss_ratio>.65 and (an<7 or next_ratio>1.5):continue
   if an==1 and balance<6 and next_ratio>1.:continue
   slot=int(slot0);rnd=round(f[1]*24);g=e.game(slot)
   # Each distinct visible shop may be reconsidered after reroll. No episode seed is used in decisions.
   stamp=(rnd,round(balance),tuple(o.tok_i[row,np.flatnonzero(o.tok_i[row,:,0].numpy()==4),1].tolist()))
   if self.mark.get(slot)==stamp:continue
   self.mark[slot]=stamp
   mac={8,9,10,11,12,13};allowed=[j for j in range(n) if kind[j] in mac and arr[j,3]==0 and arr[j,6]==0]
   if len(allowed)<2:continue
   bypol=sorted(allowed,key=lambda j:-L[row,j])
   # Include both reroll and the best immediate scoring upgrade even if their prior was low.
   def bid(j):
    ti=arr[j,1]
    return float(o.tok_f[row,ti,26]) if ti>=0 and kind[j] in (8,9,10) else -4.
   alts=[]
   for j in (ui,*bypol[:3],*sorted(allowed,key=bid,reverse=True)[:1],*(j for j in allowed if kind[j] in (12,13))):
    if j not in alts:alts.append(j)
   alts=alts[:5];acts=[g.factored_to_code(j,0,0,0) for j in alts]
   if None in acts:continue
   ig=len(group);group.append((row,alts,g.blinds_cleared,g.round))
   W=max(2,self.n)
   for k in range(W):
    base=g.clone();base.resample_hidden(f'PROC-{rnd}-{int(balance)}-{n}-{k}')
    for a,ac in enumerate(acts):
     w=base.clone();w.step(ac);w.allow_skip=False
     roots.append((ig,k,a,w))
  if not group:return chosen
  W=max(2,self.n);A=max(len(x[1]) for x in group);Q=np.zeros((len(group),W,A));waiting=list(roots);cap=48
  # Compare continuations at equal game progress, not merely after equal action counts.
  def stepworld(arg):
   g,d,act=arg;cmd=code(g,d,*act)
   if cmd is None:raise RuntimeError('counterfactual policy emitted an invalid code')
   g.step(cmd)
  for t in range(cap):
   todo=[]
   for gr,k,a,w in waiting:
    if not w.is_terminal() and w.blinds_cleared<=group[gr][2]:todo.append((gr,k,a,w))
   if not todo:break
   gs=[r[3] for r in todo]
   # reduce huge array padding; no auction of lucky seeds.
   for start in range(0,len(gs),96):
    sub=gs[start:start+96]
    ds=list(self.pool.map(lambda g:enc(g,5 if g.phase=='round' else 0),sub))
    acts=greedy_actions(self.pl,ds);list(self.pool.map(stepworld,zip(sub,ds,acts)))
   waiting=todo
  obs=[];ids=[]
  for ig,k,a,w in roots:
   if w.is_terminal():Q[ig,k,a]=1. if w.run_won else 0.
   else:ids.append((ig,k,a,w.blinds_cleared>group[ig][2]));obs.append(w)
  for start in range(0,len(obs),96):
   ds=list(self.pool.map(lambda g:g.encode(0,False,True,False),obs[start:start+96]));pr=self.worth(ds)
   for (ig,k,a,cleared),x in zip(ids[start:start+96],pr):
    # True wins and losses are 1/0. Otherwise use critic + survival, not raw chips.
    Q[ig,k,a]=.82*float(np.clip(x,0,1))+.18*float(cleared)
  for ig,(row,alts,_,_) in enumerate(group):
   vals=Q[ig,:,:len(alts)];diff=vals-vals[:,0,None]
   gap=np.maximum(0,L[row,alts[0]]-L[row,alts])
   score=diff.mean(0)-.40*diff.std(0)/W**.5-.003*np.minimum(gap,10)
   best=int(score.argmax())
   if best>0 and score[best]>.025:
    chosen[row]=alts[best];self.phase_changes+=1
  return chosen
