"""Foreground CPU transfer RL. AnteZero v0.2.0 backbone + our residual policy-gradient head
and a compute-limited tactical search in independent, player-visible determinizations.
No access to user's saves. The policy never receives seeds or evaluation audit arrays.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","5");os.environ.setdefault("MKL_NUM_THREADS","5")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse,hashlib,json,math,random,secrets,sys,time,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import antezero_sim as az
ROOT=Path(__file__).resolve().parent
AZROOT=ROOT/'.runtime/antezero/antezero-0.2.0'
WEIGHTS=AZROOT.parent/'antezero-v0.2.0.pt'
sys.path.insert(0,str(AZROOT/'agent/src'))
from antezero_agent.runtime import load_model,make_env
from antezero_agent.model import Obs,MAX_HAND
from jackdaw.core.game import random_seed
from iterate import wilson
from az_tape import actioncode
SHA='ea28506dc6a7016b73e0f921c5fe2f1b25caab34b9e13e49d9aced9d89ffaef8'
K=86
def sig(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def seeds(tag,n,start=0):
 return [random_seed(random.Random(int.from_bytes(hashlib.sha256(f'plasma-transfer-333/{tag}/{i}'.encode()).digest(),'big'))) for i in range(start,start+n)]
def features(o):
 k=o.ops[:,:,0].numpy();a=o.glob_f[:,0,None].numpy();cash=o.glob_f[:,7,None].numpy()
 J=o.glob_f[:,11,None].numpy();hands=o.glob_f[:,5,None].numpy();t=o.ops[:,:,1].numpy().clip(0,o.tok_i.shape[1]-1)
 ar=np.arange(len(k))[:,None];ft=o.tok_f.numpy()[ar,t];zone=o.tok_i.numpy()[ar,t,0]
 f=np.zeros((*k.shape,K),np.float32)
 for i in range(22):f[:,:,i]=(k==i);f[:,:,22+i]=(k==i)*a
 top=k==21; buy=(k==8)|(k==9)|(k==15);rer=k==12;left=k==13
 f[:,:,44]=(cash.clip(0,2)-1)*rer;f[:,:,45]=(cash.clip(0,2)-1)*left
 f[:,:,46]=np.clip(ft[:,:,26],-2,2)*buy; f[:,:,47]=np.clip(ft[:,:,27],-2,2)*buy
 f[:,:,48]=ft[:,:,15]*buy;f[:,:,49]=J*buy;f[:,:,50]=np.clip(ft[:,:,2],0,2)*buy
 f[:,:,51]=top*o.ops_f[:,:,2].numpy();f[:,:,52]=top*o.ops_f[:,:,1].numpy().clip(0,1)
 f[:,:,53]=(k==4)*(1-hands);f[:,:,54]=top*(1-hands)
 f[:,:,55]=np.clip(o.ops_f[:,:,6].numpy(),-3,3)*(k==17)
 f[:,:,56]=(k==11)*J;f[:,:,57]=(k==11)*cash.clip(0,2)
 f[:,:,58]=((k==8)|(k==15))*(cash<.6);f[:,:,59]=top*o.ops_f[:,:,5].numpy()
 key=o.tok_i.numpy()[ar,t,1]
 for i in range(26): f[:,:,60+i]=buy*((key*29+7)%26==i)
 return f
class Actor:
 def __init__(self,w,model,train,rng,look=0):
  self.look=None
  if look:
   from az_look import Look
   self.look=Look(model,torch.load(WEIGHTS,map_location='cpu',weights_only=True),look)
  self.w=np.asarray(w,dtype=np.float32);self.m=model;self.train=train;self.rng=rng
 @torch.inference_mode()
 def act(self,env,active):
  B=env.num_envs
  op=np.zeros(B,np.int32);cards=np.zeros(B,np.uint32);dest=np.zeros(B,np.int32)
  # Consume forced single actions without an unnecessary transformer call.
  nops=np.asarray(env.n_ops);ori=np.asarray(env.ops);idx=np.flatnonzero(active&((nops!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0)))
  grads={}
  # Fill dummy inactive slots with cheapest legal action; they never enter samples.
  for i in np.flatnonzero(~active):
   r=ori[i,0];mask=int(r[5])&0xffffffff;allow=int(r[4])&0xffffffff
   while mask.bit_count()<r[2] and allow&~mask:
    rem=allow&~mask;mask|=rem&-rem
   cards[i]=mask
   if r[6]>1 and r[7]==0:dest[i]=1
  if not len(idx):return op,cards,dest,grads
  N=int(np.asarray(env.n_tokens)[idx].max());O=int(nops[idx].max())
  def make(k,dtype):
   arr=np.asarray(getattr(env,k));arr=arr[:,:N] if k in ('tok_i','tok_f') else arr[:,:O] if k in ('ops','ops_f') else arr
   return torch.as_tensor(arr[idx],dtype=dtype)
  o=Obs(*(make(k,t) for k,t in (('tok_i',torch.long),('tok_f',torch.float32),('glob_i',torch.long),('glob_f',torch.float32),('ops',torch.long),('ops_f',torch.float32),('n_ops',torch.long),('n_tokens',torch.long),('n_hand',torch.long))))
  cls,tok,oe,logits=self.m.encode(o,T=N,O=O)
  F=features(o);L=logits.numpy()+F@self.w
  if self.train:
   # Only strategic or close combat moves are stochastic, near the pretrained policy.
   temp=.85
   p=np.exp(np.maximum(-80,(L-L.max(axis=1,keepdims=True))/temp));p*=np.arange(O)[None,:]<o.n_ops.numpy()[:,None];p/=p.sum(axis=1,keepdims=True)
   local=(self.rng.random(len(idx))[:,None]>np.cumsum(p,axis=1)).sum(axis=1).clip(0,O-1)
   gg=(F[np.arange(len(idx)),local]-np.einsum('bs,bsk->bk',p,F))/temp
   for ri,i in enumerate(idx):
    if p[ri,local[ri]]<.999:
     grads[int(i)]=gg[ri].copy()
  else:
   local=L.argmax(axis=1)
   if self.look is not None:local=self.look(env,idx,o,L,local)
  op[idx]=local;ar=torch.arange(len(idx));tidx=torch.as_tensor(local);row=o.ops[ar,tidx];oea=oe[ar,tidx]
  # The op already supplies required cards. Game.decode ORs the pointer's
  # additional selections into them. No call for a fixed scored play.
  sel=(row[:,3]>0)&(row[:,4]!=row[:,5]);seq=torch.full((len(idx),5),-1,dtype=torch.long)
  if sel.any():
   take=torch.where(sel)[0];mask,sq,*_=self.m._card_steps(cls[take],tok[take],oea[take],row[take],o.n_hand[take],lambda s,logits,ma:logits.argmax(-1))
   cards[idx[take.numpy()]]=mask.numpy().astype(np.uint32);seq[take]=sq
  move=row[:,6]>0
  if move.any():
   take=torch.where(move)[0];dl,_,_=self.m._dest_logits(cls[take],tok[take],oea[take],o.ops_f[ar,tidx,az.OP_ORDER_GAIN][take],row[take],seq[take])
   dest[idx[take.numpy()]]=dl.argmax(-1).numpy()
  return op,cards,dest,grads

def empty(seed):return dict(seed=seed,win=0,seen=set(),single=set(),p={},u={},boss=set(),trace=[],ret=np.zeros(4),interventions=0)
def finish(s,a,ep):
 # The env instrumentation observes the result BEFORE auto reset.
 a0,ph,boss,target,old,a1,nph,score,raw,run_won,defeated,bones,played,cc,cb,step,slot=a.tolist()
 saved=bool(bones and target>0 and score>=target*.25)
 valid=bool(a0==8 and ph==1 and boss and played and nph==4 and a1>a0 and defeated and cc==cb+1 and (score>=target or saved))
 assert (valid==bool(run_won)==bool(ep[5])) and not ep[9] and not ep[10] and ep[2]=='b_plasma' and ep[3]==4 and ep[1]==s['seed'],('uncertified end',a,ep)
 s.update(win=int(valid),ante=int(a0),steps=int(step),seen=sorted(s['seen']),single=sorted(s['single']),ret=s['ret'].tolist(),
  proof=dict(before_ante=int(a0),after_ante=int(a1),phase0=int(ph),phase1=int(nph),boss=bool(boss),played=bool(played),target=target,score=score,raw_won=bool(raw),run_won=bool(run_won),boss_defeated=bool(defeated),cleared_before=int(cb),cleared_after=int(cc),bones=saved))
 return {k:v for k,v in s.items() if k not in ('p','u','trace','boss')}
def run(m,c,seedlist,w,guard,level,batch,train=False,rngseed=1,look=0,tapes=False):
 B=min(batch,len(seedlist));e=make_env(c,num_envs=B,seed=12651,backs=['b_plasma'],stakes=[4],endless=False,max_ante=8,threads=5,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=False)
 e.set_seeds(list(range(B)),seedlist[:B])
 pos=B;rs=[empty(s) for s in seedlist[:B]];rows=[];trajectories=[];active=np.ones(B,bool);waitslots=[]
 actor=Actor(w,m,train,np.random.default_rng(rngseed),look=look)
 while len(rows)<len(seedlist):
  op,card,dest,grad=actor.act(e,active)
  changed=np.zeros(B,np.int32)
  if guard:
   moves=np.asarray(e.guard_moves(op.tolist(),card.tolist(),dest.tolist(),guard,level),dtype=np.int64)
   op=moves[:,0].astype(np.int32);card=moves[:,1].astype(np.uint32);dest=moves[:,2].astype(np.int32);changed=moves[:,3]
  if tapes:
   picked=np.asarray(e.ops)[np.arange(B),op]
   for i in np.flatnonzero(active):rs[i].setdefault('tape',[]).append(actioncode(picked[i],card[i],dest[i]))
  _,done,trunc=e.step(op,card,dest);q=np.asarray(e.audit_last());ends={int(ep[0]):ep for ep in e.pop_episodes()}
  for i in np.flatnonzero(active):
   s=rs[i];a=q[i];ante,phase,is_boss,target,old,nexta,nextph,score,raw,won,defeated,bones,play,after,before,_,slot=a
   parts=np.zeros(4);an=int(ante)
   if phase==1 and is_boss:s['seen'].add(an)
   if play and phase==1 and target>0:
    if is_boss and score-old>=target:s['single'].add(an)
    if is_boss and nextph==4 and after>before and an<8 and an not in s['boss']:
     s['boss'].add(an);parts[1]=.04
    prev=max(s['p'].get(an,0), min(1,old/target));cur=min(1,score/target);parts[2]=.005*max(0,cur-prev);s['p'][an]=max(prev,cur)
    if not(is_boss and an==8):
     pot=.001*math.log2(max(1,min(4,(score-old)/target)));u=s['u'].get(an,0);parts[3]=max(0,pot-u);s['u'][an]=max(pot,u)
   parts[0]=float(won and nextph==4 and is_boss and an==8 and after>before)
   s['ret']+=parts
   s['interventions']+=int(changed[i])
   if train:s['trace'].append((an,int(phase),grad.get(i) if not changed[i] else None,tuple(parts)))
   if done[i] or trunc[i]:
    rows.append(finish(s,a,ends[i]));assert rows[-1]['win']==s['ret'][0]
    if train:trajectories.append(s['trace'])
    active[i]=False;waitslots.append(int(i))
  if pos<len(seedlist) and (len(waitslots)>=max(1,B//6) or not active.any()):
   n=min(len(waitslots),len(seedlist)-pos);ids=waitslots[:n];ss=seedlist[pos:pos+n]
   e.set_seeds(ids,ss)
   for i,s in zip(ids,ss):rs[i]=empty(s);active[i]=True
   waitslots=waitslots[n:];pos+=n
 assert len(rows)==len(seedlist) and set(x['seed'] for x in rows)==set(seedlist) and e.invalid_actions()==0,('panel/legality',len(rows),e.invalid_actions())
 if actor.look is not None:
  print('macro look:',actor.look.examined,'close decisions,',actor.look.replaced,'changed',flush=True);actor.look.close()
 return rows,trajectories
def summ(rows):
 n=len(rows);w=sum(x['win'] for x in rows)
 return dict(n=n,wins=w,rate=w/n,ci95=wilson(w,n),mean_ante=round(float(np.mean([r['ante'] for r in rows])),3),
  overrides=sum(r['interventions'] for r in rows),steps=sum(r['steps'] for r in rows),rejected_win_flags=sum(r['proof']['raw_won'] and not r['win'] for r in rows),
  late={str(a):{'reached':sum(a in r['seen'] for r in rows),'single':sum(a in r['single'] for r in rows)} for a in range(5,9)})
def init_model(threads=5):
 torch.set_num_threads(threads);torch.set_num_interop_threads(1)
 assert sig(WEIGHTS)==SHA,'bad checkpoint'
 m,c,_=load_model(WEIGHTS,'cpu');c.env.threads=5
 return m,c
def main():
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['dev','train','test']);p.add_argument('name');p.add_argument('--n',type=int,default=96);p.add_argument('--rounds',type=int,default=1);p.add_argument('--seed',default='trainingM');p.add_argument('--batch',type=int,default=48);p.add_argument('--threads',type=int,default=5);p.add_argument('--guard',type=int,default=0);p.add_argument('--level',type=int,default=3);p.add_argument('--look',type=int,default=0);p.add_argument('--init');p.add_argument('--lr',type=float,default=.13);p.add_argument('--offset',type=int,default=0);a=p.parse_args()
 assert read(ROOT/'runs/verify.json')['passed']
 d=ROOT/'runs'/a.name;d.mkdir(exist_ok=False);w=np.zeros(K,np.float32)
 if a.init:w=np.array(read(a.init)['w'],np.float32)
 alg='AnteZero v0.2.0, frozen 6.284M transformer + learned 86-feature residual op policy + optional visible-only rescue'
 plan=dict(algorithm=alg,base_sha256=SHA,w=w.tolist(),guard=a.guard,level=a.level,
  code={f:sig(ROOT/f) for f in ['az_campaign.py','az_guard.rs','az_patch.py','az_quickmask.rs','az_look.py']},binding_sha256=sig(az.__file__),config=vars(a))
 write(d/'frozen.json',plan)
 if a.kind=='test':
  assert a.n>=1000 and a.rounds==1
  tag=secrets.token_hex(20)
 else:tag=a.seed
 write(d/'protocol.json',dict(name=a.kind,count=a.n,rounds=a.rounds,tag=tag,offset=a.offset,checkpoint_sha256=sig(d/'frozen.json'),threshold='Wilson 95% lower > 0.50, no errors; each seed played once',back='b_plasma',stake=4))
 m,c=init_model(a.threads);moment=np.zeros(K);var=np.zeros(K);baselines={};stats=[]
 for g in range(a.rounds):
  ss=seeds(tag,a.n,a.offset+g*a.n);t=time.monotonic();rows,tr=run(m,c,ss,w,a.guard,a.level,a.batch,a.kind=='train',rngseed=449+g+a.offset,look=a.look)
  out=summ(rows);out['elapsed']=round(time.monotonic()-t,1);stats.append(out)
  write(d/f'games{g+1:02}.json',rows);write(d/'summary.json',stats)
  print(a.kind,g+1,json.dumps(out),flush=True)
  if a.kind=='train':
   grad=np.zeros(K);values={};aux=max(0,1-g/max(1,a.rounds-1))
   for ep in tr:
    R=0.
    for an,phase,gg,r in reversed(ep):
     R+=r[0]+aux*sum(r[1:])
     key=(an,phase);values.setdefault(key,[]).append(R)
     if gg is not None:grad+=(R-baselines.get(key,.54))*gg
   baselines={k:float(np.mean(v)) for k,v in values.items()}
   grad/=len(tr);grad-=.075*w
   norm=np.linalg.norm(grad);grad/=max(1.,norm/2.)
   moment=.6*moment+.4*grad;var=.90*var+.10*grad*grad
   w=np.clip(w+a.lr*(moment/(1-.6**(g+1)))/(np.sqrt(var/(1-.90**(g+1)))+.04),-1.3,1.3).astype(np.float32)
   write(d/f'adapter{g+1:02}.json',dict(w=w.tolist(),backbone=SHA,round=g+1,trained_episodes=a.n*(g+1),guard=a.guard,level=a.level))
if __name__=='__main__':main()
