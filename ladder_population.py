"""Ladder variant: stake is explicit both in reset and terminal validation. Input/output contract matches az_campaign; archived certificates remain untouched."""
import numpy as np,math
from az_campaign import Actor,make_env,actioncode
from ladder_disable import disabled_proof
def empty(seed):return dict(seed=seed,win=0,seen=set(),single=set(),p={},u={},boss=set(),trace=[],ret=np.zeros(4),interventions=0)
def finish(s,a,ep,stake,disable=None):
 # The env instrumentation observes the result BEFORE auto reset.
 a0,ph,boss,target,old,a1,nph,score,raw,run_won,defeated,bones,played,cc,cb,step,slot=a.tolist()
 saved=bool(bones and target>0 and score>=target*.25)
 valid=bool(disable is not None) or bool(a0==8 and ph==1 and boss and played and nph==4 and a1>a0 and defeated and cc==cb+1 and (score>=target or saved))
 assert (valid==bool(run_won)==bool(ep[5])) and not ep[9] and not ep[10] and ep[2]=='b_plasma' and ep[3]==stake and ep[1]==s['seed'],('uncertified end',a,ep)
 s.update(win=int(valid),ante=int(a0),steps=int(step),seen=sorted(s['seen']),single=sorted(s['single']),ret=s['ret'].tolist(),
  proof=dict(before_ante=int(a0),after_ante=int(a1),phase0=int(ph),phase1=int(nph),boss=bool(boss),played=bool(played),target=target,score=score,raw_won=bool(raw),run_won=bool(run_won),boss_defeated=bool(defeated),cleared_before=int(cb),cleared_after=int(cc),bones=saved))
 if disable is not None:s['proof']['disabled_boss_clear']=disable
 return {k:v for k,v in s.items() if k not in ('p','u','trace','boss')}
def roll(m,c,seedlist,w,guard,level,batch,train=False,rngseed=1,look=0,tapes=False,*,stake=4,actor_cls=None,actor_kw=None,skip=False,option_ids=None):
 # Training-only option id independent of the observed seed, reassigned explicitly at reset.
 if option_ids is None:option_ids=np.zeros(len(seedlist),dtype=np.int32)
 assert len(option_ids)==len(seedlist)
 B=min(batch,len(seedlist));e=make_env(c,num_envs=B,seed=12651,backs=['b_plasma'],stakes=[stake],endless=False,max_ante=8,threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=skip)
 e.set_seeds(list(range(B)),seedlist[:B])
 pos=B;rs=[empty(s) for s in seedlist[:B]];rows=[];trajectories=[];active=np.ones(B,bool);waitslots=[]
 actor=(actor_cls or Actor)(w,m,train,np.random.default_rng(rngseed),look=look,**(actor_kw or {}))
 assigned=np.array(option_ids[:B]);actor.set_options(assigned)
 while len(rows)<len(seedlist):
  op,card,dest,grad=actor.act(e,active)
  changed=np.zeros(B,np.int32)
  if guard:
   moves=np.asarray(e.guard_moves(op.tolist(),card.tolist(),dest.tolist(),guard,level),dtype=np.int64)
   op=moves[:,0].astype(np.int32);card=moves[:,1].astype(np.uint32);dest=moves[:,2].astype(np.int32);changed=moves[:,3]
  if tapes:
   picked=np.asarray(e.ops)[np.arange(B),op]
   for i in np.flatnonzero(active):rs[i].setdefault('tape',[]).append(actioncode(picked[i],card[i],dest[i]))
  audit_only={}
  for i in np.flatnonzero(active & (e.glob_f[:,0]==1.) & (e.glob_f[:,29]>.5) & (e.glob_i[:,0]==1)):
   q0=e.ops[i,op[i]]
   if q0[0] not in (3,21): # independently record non-play final-boss transitions for the auditor only.
    audit_only[i]=(e.game(int(i)),actioncode(q0,card[i],dest[i]))
  _,done,trunc=e.step(op,card,dest);q=np.asarray(e.audit_last());ends={int(ep[0]):ep for ep in e.pop_episodes()}
  for i in np.flatnonzero(active):
   s=rs[i];a=q[i];ante,phase,is_boss,target,old,nexta,nextph,score,raw,won,defeated,bones,play,after,before,_,slot=a
   parts=np.zeros(4);an=int(ante)
   if phase==1 and is_boss:s['seen'].add(an)
   if play and phase==1 and target>0 and 1<=an<=8:
    if is_boss and score-old>=target:s['single'].add(an)
    if is_boss and nextph==4 and after>before and an<8 and an not in s['boss']:
     s['boss'].add(an);parts[1]=.04
    prev=max(s['p'].get(an,0), min(1,old/target));cur=min(1,score/target);parts[2]=.005*max(0,cur-prev);s['p'][an]=max(prev,cur)
    if not(is_boss and an==8):
     pot=.001*math.log2(max(1,min(4,(score-old)/target)));u=s['u'].get(an,0);parts[3]=max(0,pot-u);s['u'][an]=max(pot,u)
   parts[0]=float(won and nextph==4 and is_boss and an==8 and after>before)
   s['ret']+=parts
   s['interventions']+=int(changed[i])
   if train and (i in grad or parts.any()):s['trace'].append((an,int(phase),grad.get(i) if not changed[i] else None,tuple(parts)))
   if done[i] or trunc[i]:
    exception=disabled_proof(audit_only[i][0].clone(),audit_only[i][1]) if i in audit_only and a[9] and not a[12] else None
    if a[9] and not a[12] and exception is None:
     if i in audit_only:
      g,ac=audit_only[i];pre=g.canonical();g.step(ac);post=g.canonical()
      summary=lambda dd:{k:v for k,v in dd.items() if k in ('blind.name','blind.disabled','blind.chips','blind_states.Boss','ante','won') or (k.endswith('.key') and k.startswith(('joker.','jokers.','consum.')))}
      raise ValueError(('unverified nonplay terminal',ac,summary(pre),summary(post),g.chips,g.blind_chips,g.run_won))
     raise ValueError(('expected auditing snapshot not recorded',a.tolist()))
    s['option']=int(assigned[i]);rows.append(finish(s,a,ends[i],stake,exception));assert rows[-1]['win']==s['ret'][0]
    if train:trajectories.append(s['trace'])
    active[i]=False;waitslots.append(int(i))
  if pos<len(seedlist) and (len(waitslots)>=max(1,B//6) or not active.any()):
   n=min(len(waitslots),len(seedlist)-pos);ids=waitslots[:n];ss=seedlist[pos:pos+n]
   e.set_seeds(ids,ss)
   for i,s in zip(ids,ss):rs[i]=empty(s);active[i]=True
   assigned[ids]=option_ids[pos:pos+n];actor.set_options(assigned);waitslots=waitslots[n:];pos+=n
 assert len(rows)==len(seedlist) and set(x['seed'] for x in rows)==set(seedlist) and e.invalid_actions()==0,('panel/legality',len(rows),e.invalid_actions())
 if actor.look is not None:
  print('macro look:',actor.look.examined,'close decisions,',actor.look.replaced,'changed',flush=True);actor.look.close()
 return rows,trajectories
