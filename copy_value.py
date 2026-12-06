"""Blue-specific learned state valuation for shop search. Supervise only from independent
training trajectories. Held validation splits by whole game, never by action. No player saves."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,time,io,base64
import numpy as np,torch
from torch import nn
from pathlib import Path
from az_campaign import ROOT,WEIGHTS,az,read,write,seeds,summ,sig
from ladder_e import Delta
from ladder_finetune import Specialist,deploy,obs_from
from ladder_market import SurvivalLook
from ladder_search import stack
from ladder_ov import OVEncoder
from ladder_checked import run
from antezero_agent.critic import Critic
from copy_curriculum import OUT,registry,checked,source_unchanged
from ladder_store import sha,encode,verdict
from copy_decisions import gate as sharedgate
N=282
def credit(m):
 ck=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
 cr=Critic(m.cfg,ck['critic'].get('fx'));cr.load_state_dict(ck['critic']);cr.eval();cr.encoder=OVEncoder(cr.encoder,'a020v');return cr
def features(cr,o):
 h=cr._cls(o); old=cr.w_head(h).flatten().sigmoid();cat=(cr.v_head(h).softmax(-1)*cr.centers).sum(-1)
 f=o.glob_f;typ=o.glob_i[:,0];raw=torch.stack([f[:,0],f[:,1],f[:,7].clamp(-1,4),f[:,11],f[:,10],f[:,13],f[:,9],f[:,12],f[:,14],f[:,15],f[:,16],f[:,17],
     f[:,155].clamp(-3,3),f[:,156].clamp(0,3),f[:,157],f[:,158].clamp(-3,3),f[:,159].clamp(0,3),f[:,160],f[:,37],f[:,38],
     (typ==0).float(),(typ==1).float(),(typ==2).float(),(typ==3).float(),old,cat],-1)
 return torch.cat((h.clamp(-8,8),raw),-1)
class Probe(Specialist):
 def __init__(self,w,m,train,rng,look=0,*,cr,config,net):
  super().__init__(w,m,False,rng,0,config=config,net=net);self.cr=cr
 @torch.inference_mode()
 def act(self,e,ac):
  op,cm,dest,unused=super().act(e,ac);u={}
  pp=e.glob_i[:,0];ids=np.flatnonzero(ac & (self.rng.random(len(ac))<np.where(pp==1,.038,np.where(pp==0,.52,np.where(pp==2,.24,.42)))))
  if len(ids):
   o=obs_from(e,ids);f=features(self.cr,o).numpy().astype(np.float16)
   for i,vec in zip(ids,f):u[int(i)]=vec.copy()
  return op,cm,dest,u
class Val(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.Linear(N,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.10),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,2))
 def forward(self,x):return self.body(x)
 def dump(self):
  b=io.BytesIO();np.savez_compressed(b,**{k:t.detach().numpy() for k,t in self.state_dict().items()});return base64.b64encode(b.getvalue()).decode('ascii')
 def restore(self,x):
  with np.load(io.BytesIO(base64.b64decode(x)),allow_pickle=False) as d:self.load_state_dict({k:torch.from_numpy(d[k].copy()) for k in d.files})
class BlueValue(SurvivalLook):
 def __init__(self,*args,vnet,**kw):super().__init__(*args,**kw);self.vnet=vnet
 def worth(self,ds):
  o=stack(ds);x=features(self.critic,o);p=self.vnet(x).sigmoid()
  return (.71*(.87*p[:,0]+.13*p[:,1])+.29*(.55*x[:,-2]+.45*x[:,-1])).numpy()
class WithValue(Specialist):
 def __init__(self,w,m,train,rng,look=0,*,config,net,vnet):
  super().__init__(w,m,train,rng,0,config=config,net=net)
  self.look=BlueValue(m,torch.load(WEIGHTS,map_location='cpu',weights_only=True),look,config['market'],vnet=vnet)
def go(m,c,p,panel,bs):
 net=Delta();net.restore(p['delta']);net.eval();v=Val();v.restore(p['blue_value']);v.eval()
 return run(m,c,panel,p['w'],p['guard'],1,bs,False,0,p['look'],True,stake=p['stake'],actor_cls=WithValue,actor_kw=dict(config=p,net=net,vnet=v),skip=True)[0]
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='BLUE-COPY-DEV-01');q.add_argument('--n',type=int,default=64);q.add_argument('--batch',type=int,default=96);q.add_argument('--parts',type=int,default=10);a=q.parse_args()
 p=read(a.p);n=p['stake'];s,_=registry();assert source_unchanged();checked(s,n,p);d=OUT/a.out;d.mkdir(exist_ok=False);m,c=deploy(p);st=time.monotonic()
 if a.verb!='train':
  assert p['value_code']==sig(__file__)
  if a.verb=='gate':
   import copy_decisions
   copy_decisions.play=go
   return sharedgate(s,n,p,m,c,d)
  ss=seeds(a.tag,a.n);write(d/'plan.json',dict(seeds=ss,h=sha(encode(p))));rr=go(m,c,p,ss,a.batch);write(d/'summary.json',summ(rr));write(d/'games01.json',rr);print('DEV',summ(rr),flush=True);return
 cr=credit(m);head=Delta();head.restore(p['delta']);head.eval();xs=[];ys=[];gids=[];write(d/'plan.json',dict(tag=a.tag,parts=a.parts,training_runs=a.parts*a.n,held_split='by whole game',n=a.n))
 for k in range(a.parts):
  ss=seeds(a.tag,a.n,a.n*k);rr,tr=run(m,c,ss,p['w'],7,1,a.batch,True,83192+k,0,False,stake=n,actor_cls=Probe,actor_kw=dict(config=p,net=head,cr=cr),skip=True)
  for j,(row,trace) in enumerate(zip(rr,tr)):
   anmax=0
   for ante,phase,x,parts in reversed(trace):
    if parts[1]>.0 or parts[0]>.0:anmax=max(anmax,ante)
    if x is None:continue
    xs.append(x);ys.append([row['win'],float(anmax>=ante)]);gids.append(k*a.n+j)
  write(d/f'games{k+1:02}.json',rr);print('sample',k+1,len(rr),row['proof']['phase1'],'rows total',len(xs),'sec',round(time.monotonic()-st,1),flush=True)
 X=torch.tensor(np.stack(xs),dtype=torch.float32);Y=torch.tensor(ys);ids=np.array(gids);rnd=np.random.default_rng(77451);heldset=set(rnd.choice(a.parts*a.n,size=max(1,int(a.parts*a.n*.15)),replace=False).tolist())
 te=np.array([j for j,g in enumerate(ids) if g in heldset]);tr=np.array([j for j,g in enumerate(ids) if g not in heldset]);torch.manual_seed(173081);v=Val();opt=torch.optim.AdamW(v.parameters(),lr=.00065,weight_decay=.018)
 best=None;besterr=99;loss=nn.BCEWithLogitsLoss(reduction='none');log=[]
 for epoch in range(16):
  v.train();rows=rnd.permutation(tr)
  for off in range(0,len(rows),512):
   ii=rows[off:off+512];xx=X[ii];target=Y[ii]*.985+.0075;y=v(xx)
   w=loss(y,target).mean(0);ll=w[0]+.40*w[1];opt.zero_grad();ll.backward();torch.nn.utils.clip_grad_norm_(v.parameters(),1.);opt.step()
  v.eval()
  with torch.no_grad():
   pred=v(X[te]).sigmoid();err=float((pred[:,0]-Y[te,0]).square().mean());old=float((X[te,-2]-Y[te,0]).square().mean());log.append([epoch,err,old])
   if err<besterr:besterr=err;best=v.dump()
 write(d/'validation.json',dict(epochs=log,training_rows=len(tr),held_rows=len(te),held_games=len(heldset)))
 write(d/'candidate.json',dict(p,blue_value=best,value_code=sig(__file__),value_training=dict(run=a.out,episodes=a.parts*a.n,positions=len(ids),heldout_games=len(heldset))))
 print('HELD Brier lower=better:',besterr,'generic',old,'seconds',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':main()
