"""Local finite training sessions. A development panel is NEVER the formal 40-game gate."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from az_campaign import init_model,seeds,sig,read,write,summ,K,SHA,ROOT
from ladder_sim import run
from ladder_policy import Specialist,P

def interface_hash():
 return {f:sig(ROOT/f) for f in ('ladder_sim.py','ladder_policy.py','az_campaign.py','az_look.py','az_tape.py')}

def play(m,c,ls,p,batch,train=False,seed=1,guard=None,look=None):
 return run(m,c,ls,p['w'],p['guard'] if guard is None else guard,p['level'],batch,train=train,rngseed=seed,
            look=p['look'] if look is None else look,tapes=not train,stake=p['stake'],actor_cls=Specialist,
            actor_kw={'extra':p['extra'],'mode':p['mode']},skip=bool(p['mode']))

def new_stake(parent,stake,mode=1,guard=20,look=2):
 if stake>4:
  from ladder_store import Store
  import hashlib
  lab=Path('.runtime/ladder_private')
  prefix=lab/f'stake-{stake-1}'/'frozen'
  assert (prefix/'receipt.json').is_file() and Path(parent).read_bytes()==(prefix/'next/model').read_bytes(),'previous stake not frozen or not the approved fork'
 w=read(parent)
 assert w.get('base_sha256',w.get('backbone',SHA))==SHA
 return dict(version=1,stake=stake,deck='b_plasma',backbone=SHA,parent_sha256=sig(parent),w=w['w'],extra=w.get('extra',[0.]*P),mode=mode,guard=guard,level=1,look=look,code_hashes=interface_hash())
def validate_gate(m,c,p,lab):
 from ladder_store import Store,sha,encode
 s=Store(Path(os.environ['APPDATA'])/'Balatro',lab);n=p['stake'];d=s.stage(n)
 blob=encode(p); h=sha(blob)
 if not d.exists():pro=s.start(n,blob)
 else:
  pro=read(d/'protocol.json');assert pro['candidate_sha256']==h and (d/'candidate').read_bytes()==blob
 assert not (d/'gate-start.json').exists(),'one pass only; no retrying this panel'
 write(d/'gate-start.json',dict(candidate_sha256=h,engine='AZ v0.2',count=40))
 rows,_=play(m,c,pro['seeds'],p,40)
 report=dict(stake=n,back='b_plasma',candidate_sha256=h,games=[{**r,'error':False,'truncated':False,'candidate_sha256':h,'back':'b_plasma','stake':n} for r in rows])
 from ladder_store import verdict
 assert len(rows)==40 and len(set(x['seed'] for x in rows))==40 and all(verdict(r['proof'])==r['win'] for r in rows)
 write(d/'gate-result.json',report); print('FROZEN-CANDIDATE GATE',summ(rows),flush=True)
 return report

def cli():
 ap=argparse.ArgumentParser();ap.add_argument('verb',choices=['train','dev','gate']);ap.add_argument('--stake',type=int,default=4);ap.add_argument('--rounds',type=int,default=1);ap.add_argument('--n',type=int,default=64);ap.add_argument('--batch',type=int,default=40);ap.add_argument('--seed',required=True);ap.add_argument('--out',required=True);ap.add_argument('--parent',default='runs/az_formal_01/frozen.json');ap.add_argument('--init');ap.add_argument('--mode',type=int,default=1);ap.add_argument('--guard',type=int,default=20);ap.add_argument('--look',type=int,default=2);ap.add_argument('--lr',type=float,default=.065);args=ap.parse_args()
 assert 4<=args.stake<=8 and args.rounds>0 and args.n>0 and args.guard>=0 and args.look>=0
 p=read(args.init) if args.init else new_stake(args.parent,args.stake,args.mode,args.guard,args.look);assert p['stake']==args.stake and p['code_hashes']==interface_hash()
 d=ROOT/'runs'/'ladder'/args.out;d.mkdir(exist_ok=False,parents=True)
 write(d/'plan.json',dict(cfg=vars(args),stake=p['stake'],candidate=p,training_seed_family=args.seed))
 m,c=init_model(5)
 if args.verb=='gate':
  res=validate_gate(m,c,p,ROOT/'.runtime/ladder_private');write(d/'gate-summary.json',dict(wins=sum(r['win'] for r in res['games']),n=40,candidate_sha256=res['candidate_sha256']));return
 w=np.r_[p['w'],p['extra']].astype(np.float32);center=w.copy();v=np.zeros_like(w);u=v.copy();base={};history=[]
 for gen in range(args.rounds):
  ss=seeds(args.seed,args.n,gen*args.n);rngseed=221018+gen
  start=time.monotonic()
  rows,tr=play(m,c,ss,p,args.batch,args.verb=='train',rngseed,guard=p['guard'] if args.verb=='dev' else 8,look=p['look'] if args.verb=='dev' else 0)
  result=summ(rows);result['seconds']=round(time.monotonic()-start,1);print(args.verb,gen+1,json.dumps(result),flush=True);history.append(result);write(d/'history.json',history);write(d/f'games{gen+1:02}.json',rows)
  if args.verb!='train':continue
  grad=np.zeros_like(w);vals={};norms=[]
  for trajectory in tr:
   gain=0.;aux=max(.15,1-gen/max(1,args.rounds-1))
   for ante,ph,g,r in reversed(trajectory):
    gain+=r[0]+aux*sum(r[1:]);key=(ante,ph);vals.setdefault(key,[]).append(gain)
    if g is not None:
     grad+=np.clip(gain-base.get(key,.57),-1.1,1.1)*g
  base={k:float(np.mean(t)) for k,t in vals.items()}
  grad/=len(tr);grad-=.24*(w-center);grad/=max(1.,np.linalg.norm(grad)/3.)
  u=.72*u+.28*grad;v=.94*v+.06*grad**2
  rate=np.full_like(w,args.lr);rate[K:K+96]*=.22
  w=np.clip(w+rate*(u/(1-.72**(gen+1)))/(np.sqrt(v/(1-.94**(gen+1)))+.055),-1.7,1.7)
  p=dict(p,w=w[:K].tolist(),extra=w[K:].tolist(),train_episodes=(gen+1)*args.n,training_stage=args.out)
  write(d/f'candidate{gen+1:02}.json',p)
if __name__=='__main__':cli()
