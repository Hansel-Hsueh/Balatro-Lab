"""Low-variance specialist PPO: mix on-policy GAE from the pretrained public-state
critic with true win returns and matched-seed difficulty controls. Freeze the backbone."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch,numpy as np,time,argparse
from pathlib import Path
from collections import defaultdict
from ladder_e import EG,Delta,init,make,ROOT,read,write,sig,seeds,summ,WEIGHTS,D,az
from ladder_checked import run
from ladder_ov import OVEncoder
from antezero_agent.critic import Critic
class Guided(EG):
 def __init__(self,w,model,train,rng,look=0,*,net,config,critic):
  super().__init__(w,model,train,rng,look=look,net=net,config=config);self.cr=critic
 @torch.inference_mode()
 def act(self,e,active):
  op,cm,de,gr=super().act(e,active)
  if self.train and self.wrap.last is not None and gr:
   o=self.wrap.last[-1];h=self.cr._cls(o)
   pv=.72*(self.cr.v_head(h).softmax(-1)*self.cr.centers).sum(-1)+.28*self.cr.w_head(h).flatten().sigmoid()
   pv=pv.float().clamp(0,1).numpy()
   ori=np.asarray(e.ops);idx=np.flatnonzero(active&((np.asarray(e.n_ops)!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0)))
   for j,ei in enumerate(idx):
    if ei in gr:gr[ei]=(*gr[ei],float(pv[j]))
  return op,cm,de,gr
def update(net,opt,trajectories,outcomes,aux,rnd):
 peers=defaultdict(list)
 for r in outcomes:peers[r['seed']].append(r['win']+aux*sum(r['ret'][1:]))
 steps=[]
 for ep,res in zip(trajectories,outcomes):
  trip=[];chosen=None;running=0
  for an,ph,info,parts in ep:
   if info is not None:
    if chosen is not None:trip.append((chosen,running))
    chosen=info;running=0
   running+=parts[0]+aux*sum(parts[1:])
  if chosen is not None:trip.append((chosen,running))
  score=res['win']+aux*sum(res['ret'][1:]);a=0.;vnext=0.;mc=0.
  other=peers[res['seed']];opponent=(sum(other)-score)/max(1,len(other)-1)
  for info,re in reversed(trip):
   *pack,v=info
   mc+=re;v=max(0,min(1,v))
   a=re+vnext-v+.88*a
   steps.append((pack, .76*a+.15*(mc-v)+.09*(mc-opponent)));vnext=v
 rng=np.random.default_rng(rnd)
 A=np.array([s[1] for s in steps],np.float32);A=(A-A.mean())/max(.04,A.std());A=np.clip(A,-4,4)
 net.train()
 for epoch in range(3):
  order=rng.permutation(len(steps))
  for off in range(0,len(order),448):
   ii=order[off:off+448];long=max(len(steps[j][0][2]) for j in ii)
   X=np.zeros((len(ii),long,D),np.float32);ids=np.zeros((len(ii),long),np.int64);prior=np.full((len(ii),long),-1e7,np.float32);pick=[];before=[]
   for t,j in enumerate(ii):
    x,id,lg,k,lp=steps[j][0];n=len(lg);X[t,:n]=x;ids[t,:n]=id;prior[t,:n]=lg;pick.append(k);before.append(lp)
   b=torch.from_numpy(prior);lg=(b+net(torch.from_numpy(X),torch.from_numpy(ids)))/.85
   l=lg.log_softmax(-1);lp=l[torch.arange(len(ii)),pick];shift=(lp-torch.tensor(before)).clamp(-3,3)
   ratio=shift.exp();adv=torch.from_numpy(A[ii]);kl=(l.exp()*(l-(b/.85).log_softmax(-1))).sum(-1).mean()
   loss=-torch.minimum(ratio*adv,ratio.clamp(.83,1.17)*adv).mean()+.04*kl+.15*(shift**2).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.55);opt.step()
 net.eval();return len(steps)
def main():
 q=argparse.ArgumentParser();q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--lo',type=int,default=0);q.add_argument('--hi',type=int,required=True);q.add_argument('--groups',type=int,default=48);q.add_argument('--rep',type=int,default=3);q.add_argument('--seed',default='L4-CREDIT-GAE-LAST01');q.add_argument('--batch',type=int,default=64);q.add_argument('--lr',type=float,default=.00057)
 a=q.parse_args();assert 0<=a.lo<a.hi<=12
 d=ROOT/'runs/ladder'/a.out;base=read(a.p);p=dict(base)
 if a.lo==0:d.mkdir(exist_ok=False,parents=True);write(d/'plan.json',dict(parent_hash=sig(a.p),seed=a.seed,groups=a.groups,rep=a.rep,method='mixed GAE/terminal returns, grouped controls; predetermined checkpoints 4 and 8',stake=p['stake']))
 else:
  plan=read(d/'plan.json');assert plan['parent_hash']==sig(a.p) and plan['seed']==a.seed and (a.groups,a.rep)==(plan['groups'],plan['rep'])
  p=read(d/f'candidate{a.lo:02}.json')
 assert p['stake']==4 and not (d/f'candidate{a.lo+1:02}.json').exists()
 m,c=init();ck=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
 cr=Critic(m.cfg,ck['critic'].get('fx'));cr.load_state_dict(ck['critic']);cr.eval();cr.encoder=OVEncoder(cr.encoder,'a020v')
 net=Delta();net.restore(p['delta']);net.eval();opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.005)
 if a.lo:opt.load_state_dict(torch.load(d/f'opt{a.lo:02}.pt',weights_only=True))
 for i in range(a.lo,a.hi):
  st=time.monotonic();si=seeds(a.seed,a.groups,i*a.groups);panel=sum(([s]*a.rep for s in si),[])
  rows,trs=run(m,c,panel,p['w'],8,1,a.batch,True,34951+i,0,False,stake=4,actor_cls=Guided,actor_kw=dict(net=net,config=p,critic=cr),skip=True)
  count=update(net,opt,trs,rows,max(0,1-i/6),511909+i)
  p=dict(p,delta=net.dump(),credit_window='GAE .88 + MC and matched return',train=dict(run=a.out,round=i+1,episodes=len(panel)*(i+1),unique_seeds=a.groups*(i+1)))
  write(d/f'candidate{i+1:02}.json',p);torch.save(opt.state_dict(),d/f'opt{i+1:02}.pt')
  write(d/f'games{i+1:02}.json',rows);s=summ(rows);s.update(gradient_positions=count,seconds=time.monotonic()-st);write(d/f'summary{i+1:02}.json',s);print(i+1,s,flush=True)
if __name__=='__main__':main()
