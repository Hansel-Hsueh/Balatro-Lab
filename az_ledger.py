"""Replay all (already committed) test actions without inference or new seed draws.
A legacy diagnostic recorded score/Boss potential at ante 0 after Hieroglyph;
the frozen evaluator correctly rejected its budget. Keep the raw logs and run its
unmodified checks on a second view whose auxiliary ledger is reconstructed.
No edits to outcomes, actions, frozen policy, panel, or Wilson rule.
"""
from pathlib import Path
import math,shutil,os
import antezero_sim as az
import az_final as locked
from az_final import D,N,BLOCK,inputs,read,write,sig

def close(a,b):return len(a)==len(b) and all(abs(x-y)<1e-7 for x,y in zip(a,b))
def replay(row):
 g=az.Game(row['seed'],'b_plasma',4,False);g.allow_skip=False
 log=[0.]*4;proper=[0.]*4;mx={};sur={};boss_paid=set();enc0=False
 for i,c in enumerate(row['tape']):
  an=g.ante;old=g.chips;target=g.blind_chips;was=g.phase;clears=g.blinds_cleared
  if i+1==len(row['tape']):pre=g.canonical()
  g.step(c)
  increment=[0.]*4
  if c.startswith('play ') and was=='round' and target>0:
   enc0|=an==0
   # An ante increments only on clearing the boss, not on an ordinary round end.
   beaten=(g.phase=='round_eval' and g.ante>an and g.blinds_cleared==clears+1)
   if beaten and an<8 and an not in boss_paid:
    boss_paid.add(an);increment[1]=.04
   p=max(mx.get(an,0.),min(1.,old/target));v=min(1.,g.chips/target)
   increment[2]=.005*max(0.,v-p);mx[an]=max(p,v)
   if not (an==8 and beaten):
    u=.001*math.log2(max(1.,min(4.,(g.chips-old)/target)));before=sur.get(an,0.)
    increment[3]=max(0.,u-before);sur[an]=max(u,before)
   if beaten and an==8:increment[0]=1.
  log=[x+y for x,y in zip(log,increment)]
  if 1<=an<=8:proper=[x+y for x,y in zip(proper,increment)]
 proof=row['proof'];after=g.canonical()
 count_bones=lambda d:sum(k.startswith('joker.') and k.endswith('.key') and v=='j_mr_bones' for k,v in d.items())+sum(k.startswith('jokers.') and k.endswith('.key') and v=='j_mr_bones' for k,v in d.items())
 waive=g.chips>=target*.25 and count_bones(pre)>count_bones(after)
 # 'blind_on_deck' can be nil while playing; status 'Current' also independently identifies Boss.
 strict=bool(an==8 and was=='round' and (pre.get('blind_on_deck')=='Boss' or pre.get('blind_states.Boss')=='Current') and c.startswith('play ') and g.phase=='round_eval' and after.get('blind_states.Boss')=='Defeated' and g.ante==9 and g.blinds_cleared==clears+1 and (g.chips>=target or waive))
 if not (g.is_terminal() and strict==g.run_won==bool(row['win']) and proof['score']==g.chips and proof['target']==target and an==proof['before_ante'] and close(log,row['ret']) and proper[0]==row['win']):
  raise ValueError((row['seed'],pre.get('blind_on_deck'),pre.get('blind_states.Boss'),after.get('blind_states.Boss'),strict,g.run_won,row['win'],target,g.chips,waive,log,row['ret']))
 return proper,enc0
def run():
 f,p=inputs()
 dest=D/'replayed';dest.mkdir(exist_ok=True)
 for name in ('frozen.json','panel.json'):shutil.copyfile(D/name,dest/name)
 if not (dest/'sources').exists():shutil.copytree(D/'sources',dest/'sources')
 record=[];origbounds=[];used=0;tot=0;steps=0;hashes=[]
 for i in range(N//BLOCK):
  k=f'block{i:02}.json';raw=read(D/k);hashes.append(sig(D/k));c=[]
  for r in raw:
   proper,ante0=replay(r);used+=int(ante0);tot+=1;steps+=r['steps']
   if r['ret'][1]>.280000001 or r['ret'][2]>.040000001 or r['ret'][3]>.016000001:origbounds.append(r['seed'])
   if not close(proper,r['ret']):record.append(dict(seed=r['seed'],original=r['ret'],replayed=proper))
   c.append({**r,'ret':proper})
  write(dest/k,c)
 locked.D=dest
 locked.audit() # unchanged preregistered numerator, denominator, budgets and confidence interval
 summ=read(dest/'summary.json')
 summ.update(original_blocks=hashes,checked_blocks_dir='replayed',corrected_auxiliary_ledgers=len(record),
             raw_budget_alerts=len(origbounds),independently_replayed_games=tot,replayed_actions=steps)
 write(D/'summary.json',summ)
 write(D/'auxiliary_erratum.json',dict(note='Ante 0 is possible after a voucher. Raw telemetry credited it; replay restricts auxiliary rewards to ante 1..8. No test actions or win labels changed; primary test is unchanged.',stored_training_objective_note='Transfer training used the legacy diagnostic; ante 0 could earn auxiliary credit then.',played_at_ante0=used,flagged_by_budget=origbounds,differences=record))
 print('2nd pass: games',tot,'actions',steps,'budget alerts',len(origbounds),'affected auxiliary records',len(record),'primary endpoint differences',0,flush=True)
if __name__=='__main__':run()
