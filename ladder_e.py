"""Plasma specialist with a small nonlinear residual Q/policy head and grouped PPO.
Fresh training seeds are replicated ONLY within training; every evaluation seed gets one life.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,hashlib,json,time,sys,copy
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
import torch.nn as nn
from az_campaign import ROOT,WEIGHTS,SHA,sig,read,write,seeds,summ,features,Actor,K as OLD,az
from ladder_b import init
from ladder_sim import run
from ladder_policy import NetAdapter
from ladder_market import SurvivalLook
from ladder_store import Store,encode,sha,verdict
from ladder_ov import OVEncoder

D=111;NID=az.N_CENTERS;H=40
SRCS=['ladder_e.py','ladder_sim.py','ladder_policy.py','ladder_ov.py','ladder_market.py','ladder_search.py','az_campaign.py','az_look.py','az_tape.py']
def signature():return {s:sig(ROOT/s) for s in SRCS}
class Delta(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(NID,12);self.l1=nn.Linear(D+12,H);self.l2=nn.Linear(H,1)
  nn.init.normal_(self.emb.weight,std=.08);nn.init.zeros_(self.l2.weight);nn.init.zeros_(self.l2.bias)
 def forward(self,x,ids):
  return self.l2(torch.tanh(self.l1(torch.cat([x,self.emb(ids)],-1)))).squeeze(-1).clamp(-3.5,3.5)
 def dump(self):return {k:v.detach().numpy().tolist() for k,v in self.state_dict().items()}
 def restore(self,d):self.load_state_dict({k:torch.tensor(v,dtype=self.state_dict()[k].dtype) for k,v in d.items()})
class Wrap:
 def __init__(self,base,net,config):
  self.base=base;self.net=net;self.config=config;self.last=None;self.hid=None
  # Last-layer activations are the frozen transformer's learned state/action features.
  self.hk=self.base.op_score[-1].register_forward_pre_hook(lambda mod,inputs:self.remember(inputs[0]))
 def remember(self,x):self.hid=x.detach()
 def __getattr__(self,n):return getattr(self.base,n)
 def encode(self,o,T=None,O=None):
  cls,tok,oe,lg=self.base.encode(o,T=T,O=O);B,L=lg.shape
  # Pool groups of neurons instead of a second copy of the pretrained encoder.
  h=self.hid.reshape(B,L,64,-1).mean(-1).clamp(-5,5)*.55
  v=(oe[:,:,:32]*cls[:,None,:32]).clamp(-8,8)*.13
  ops=o.ops[:,:L];kind=ops[:,:,0];ix=ops[:,:,1].clamp(0,o.tok_f.shape[1]-1);ar=torch.arange(B)[:,None];item=o.tok_f[ar,ix];keys=o.tok_i[ar,ix,1].clamp(0,NID-1)
  f=o.glob_f
  cols=[item[:,:,26].clamp(-4,4)/2,item[:,:,27]/3,item[:,:,28],item[:,:,15],item[:,:,16],item[:,:,18],item[:,:,2],
        ((kind==12)|(kind==11)).float()*(f[:,7,None]/2).clamp(0,2),
        (kind==13)*(1-f[:,159,None].clamp(0,2)),(kind==12)*(1-f[:,159,None].clamp(0,2)),
        (kind==8)*(1-f[:,156,None].clamp(0,2)),o.ops_f[:,:L,2],o.ops_f[:,:L,1].clamp(0,1), (kind==4)*f[:,5,None],(kind==6)*f[:,0,None]]
  feat=torch.cat((h,v,torch.stack(cols,-1)),-1)
  prior=lg.detach().clone()
  # Base network was trained with skip masked. Explicit publicly visible skip priors.
  for i in torch.where((kind==1).any(-1))[0].tolist():
   q=(kind[i]==1).nonzero().flatten()[0];s=(kind[i]==0).nonzero().flatten()[0]
   tag=NetAdapter.selected_tag(o,i,int(o.glob_i[i,5]),int(o.glob_i[i,6]));a=round(float(f[i,0])*8);cash=float(f[i,7])*25
   bonus=-15.
   if tag==7 and a<=2 and cash<38:bonus=2.
   elif tag==24 and 20<=cash<=65:bonus=1.4
   elif tag==13 and a<=2 and float(f[i,11])<.43:bonus=.70
   elif tag==17 and a<3 and cash<10:bonus=.60
   elif tag==4 and a<3 and float(f[i,11])<.41:bonus=.65
   prior[i,q]=prior[i,s]+bonus
  # Proactive spending when the next blind is visibly under-covered. Same
  # fixed prior in training/eval; shaping never encourages cash hoarding.
  shop=(o.glob_i[:,0]==2)[:,None];risk=(1.12-f[:,159,None]).clamp(0,1.12)*(f[:,33,None]>.5)
  cash=f[:,7,None]*25
  prior+=shop*risk*((kind==12)*(cash>11)*2.6-(kind==13)*(cash>8)*2.0+
                    ((kind==8)|(kind==9)|(kind==15))*item[:,:,26].clamp(-1,3)*1.7+(kind==11)*(f[:,11,None]<.81)*1.2)
  # A hand with a guaranteed finish on the last available play is preferable to a zero-score play.
  dl=self.net(feat,keys)
  table=prior+dl;self.last=(feat,keys,prior,table,o)
  return cls,tok,oe,table
class EG(Actor):
 def __init__(self,w,model,train,rng,look=0,*,net,config):
  self.wrap=Wrap(model,net,config);super().__init__(w,self.wrap,train,rng,look=0);self.cfg=config
  if look:
   ck=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
   self.look=SurvivalLook(model,ck,look,config.get('market',1))
 def __del__(self):
  if hasattr(self,'wrap'):self.wrap.hk.remove()
 def act(self,e,active):
  self.wrap.last=None
  op,cm,de,grad=super().act(e,active)
  if not self.train or self.wrap.last is None:return op,cm,de,grad
  X,ids,prior,table,o=self.wrap.last
  ori=np.asarray(e.ops);idx=np.flatnonzero(active&((np.asarray(e.n_ops)!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0)))
  prior=prior.numpy()+features(o)@self.w
  logit=table.numpy()+features(o)@self.w
  for r,i in enumerate(idx):
   if i not in grad:continue
   n=int(o.n_ops[r]);k=int(op[i]);lg=logit[r,:n]/.85;lg-=lg.max();prob=np.exp(lg);prob/=prob.sum()
   if prob[k]>.998:grad.pop(i,None);continue
   # Copy CPU data: VecEnv buffers are overwritten by step.
   grad[i]=(X[r,:n].detach().numpy().astype(np.float16),ids[r,:n].numpy().astype(np.int16),prior[r,:n].astype(np.float16),k,float(np.log(max(1e-30,prob[k]))))
  return op,cm,de,grad

def make(parent,stake,guard,look,market):
 src=read(parent)
 if stake>4:
  pa=ROOT/'.runtime/ladder_private'/f'stake-{stake-1}'/'frozen'
  assert (pa/'receipt.json').is_file() and (Path(parent).read_bytes()==(pa/'next/model').read_bytes() or src.get('parent_sha256')==sig(pa/'next/model'))
 torch.manual_seed(84015);n=Delta()
 if src.get('delta'):n.restore(src['delta'])
 return dict(algorithm='plasma-E',code=signature(),back='b_plasma',stake=stake,backbone=SHA,engine=sig(az.__file__),w=src['w'],delta=n.dump(),
  parent_sha256=sig(parent),market=market,guard=guard,look=look,level=1)
def go(m,c,p,net,ls,batch,train=False,rngseed=991,look=None):
 return run(m,c,ls,p['w'],6 if train else p['guard'],p['level'],batch,train,rngseed,0 if train else p['look'] if look is None else look,not train,
  stake=p['stake'],actor_cls=EG,actor_kw={'net':net,'config':p},skip=True)
def optimize(net,opt,group_rows,tr,aux,rnd):
 grouped=defaultdict(list)
 for r in group_rows:grouped[r['seed']].append(float(r['win'])+aux*sum(r['ret'][1:]))
 data=[];byph=defaultdict(list)
 for r,trace in zip(group_rows,tr):
  rs=grouped[r['seed']];actual=r['win']+aux*sum(r['ret'][1:]);peer=(sum(rs)-actual)/(len(rs)-1) if len(rs)>1 else .55
  G=0.
  for an,ph,obj,parts in reversed(trace):
   G+=parts[0]+aux*sum(parts[1:])
   if obj is not None:
    # Same-seed advantage subtracts much of the luck of the initial build pools.
    byph[(an,ph)].append(G);data.append((obj,G,peer,an,ph))
 rate={k:np.mean(g) for k,g in byph.items()};rng=np.random.default_rng(rnd)
 av=np.array([g-.60*b-.40*rate[(a,h)] for obj,g,b,a,h in data],np.float32)
 av=(av-av.mean())/(av.std()+1e-4)
 if not len(data):return 0
 net.train()
 for epoch in range(3):
  inds=rng.permutation(len(data))
  for start in range(0,len(inds),384):
   jj=inds[start:start+384];N=max(len(data[j][0][2]) for j in jj)
   XX=np.zeros((len(jj),N,D),np.float32);ii=np.zeros((len(jj),N),np.int64);b=np.full((len(jj),N),-1e8,np.float32)
   choice=[];old=[]
   for row,j in enumerate(jj):
    (x,ids,lg,k,lp)=data[j][0];n=len(lg);XX[row,:n]=x;ii[row,:n]=ids;b[row,:n]=lg;choice.append(k);old.append(lp)
   base=torch.from_numpy(b);delta=net(torch.from_numpy(XX),torch.from_numpy(ii));l=(base+delta)/.85
   ls=l.log_softmax(-1);lp=ls[torch.arange(len(jj)),choice];ratio=(lp-torch.tensor(old)).clamp(-4,4).exp()
   adv=torch.from_numpy(av[jj]);actor=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()
   # On-policy trust region + gentle retention of the pretrained decisions.
   kl=(ls.exp()*(ls-(base/.85).log_softmax(-1))).sum(-1).mean()
   loss=actor+.045*kl+.15*torch.square(lp-torch.tensor(old)).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.45);opt.step()
 net.eval()
 return len(data)
def formal(m,c,p,net,d):
 source=Path(os.environ['APPDATA'])/'Balatro';s=Store(source,ROOT/'.runtime/ladder_private');n=p['stake']
 path=s.stage(n);assert not path.exists(),'panel exists; no blind redraw'
 blob=encode(p);h=sha(blob);pro=s.start(n,blob);write(path/'gate-start.json',dict(candidate=h,n=40,minimum=28,test='fixed fresh seeds; one play only'))
 used=set(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 for src in (ROOT/'runs/ladder').glob('*/games*.json'):used.update(r['seed'] for r in read(src))
 assert len(set(pro['seeds']))==40 and not used.intersection(pro['seeds'])
 rr,_=go(m,c,p,net,pro['seeds'],40);assert len(rr)==len({x['seed'] for x in rr})==40
 for r in rr:
  g=az.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and int(g.run_won)==verdict(r['proof'])==r['win'] and g.chips==r['proof']['score']
 rep=dict(stake=n,back='b_plasma',candidate_sha256=h,games=[dict(r,stake=n,back='b_plasma',candidate_sha256=h,truncated=False,error=False) for r in rr])
 write(path/'gate-result.json',rep);write(d/'gate.json',rep);write(d/'summary.json',summ(rr));print('Formal 40:',summ(rr),flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev','gate']);q.add_argument('--p',default='runs/az_formal_01/frozen.json');q.add_argument('--stake',type=int,default=4);q.add_argument('--groups',type=int,default=24);q.add_argument('--rep',type=int,default=4);q.add_argument('--n',type=int,default=64);q.add_argument('--batch',type=int,default=48);q.add_argument('--rounds',type=int,default=1);q.add_argument('--out',required=True);q.add_argument('--seed',required=True);q.add_argument('--worlds',type=int,default=3);q.add_argument('--market',type=int,default=1);q.add_argument('--guard',type=int,default=22);q.add_argument('--lr',type=float,default=.00075)
 a=q.parse_args();p=read(a.p) if a.verb=='gate' else make(a.p,a.stake,a.guard,a.worlds,a.market)
 assert p['stake']==a.stake and p['code']==signature()
 d=ROOT/'runs/ladder'/a.out;d.mkdir(exist_ok=False,parents=True);write(d/'plan.json',vars(a));write(d/'input.json',p)
 m,c=init();net=Delta();net.restore(p['delta']);net.eval();opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.005)
 if a.verb=='gate':return formal(m,c,p,net,d)
 hist=[]
 for i in range(a.rounds):
  t=time.monotonic()
  if a.verb=='train':
   group=seeds(a.seed,a.groups,i*a.groups);ls=sum(([s]*a.rep for s in group),[])
   rr,tr=go(m,c,p,net,ls,a.batch,True,424288+i);sz=optimize(net,opt,rr,tr,max(.15,1-i/max(1,a.rounds-1)),i+22442)
   p['delta']=net.dump();p['train']=dict(run=a.out,round=i+1,episodes=(i+1)*len(ls),unique_seeds=(i+1)*len(group))
   write(d/f'candidate{i+1:02}.json',p)
  else:
   rr,_=go(m,c,p,net,seeds(a.seed,a.n,i*a.n),a.batch);sz=0
  s=summ(rr);s['policy_gradient_states']=sz;s['sec']=round(time.monotonic()-t,1);hist.append(s);write(d/'history.json',hist);write(d/f'games{i+1:02}.json',rr);print(a.verb,i+1,s,flush=True)
if __name__=='__main__':main()
