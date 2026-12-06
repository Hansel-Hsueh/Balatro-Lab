"""On-policy partial-backbone specialist: masked public features, low-rank updates to the
last attention/FFN block, action scorer, card pointer, and value. No user save access.
Train/evaluate foreground; saves complete minibatches, no daemon or seed retries.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import copy,base64,hashlib,io,sys,time,json,argparse,math
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn.utils import parametrize
from az_campaign import ROOT,WEIGHTS,SHA,az,init_model,read,write,sig,seeds,summ,Actor,features,Obs
from ladder_e import Delta,Wrap
from ladder_checked import run
from ladder_ov import OVEncoder
from ladder_market import SurvivalLook
from antezero_agent.model import MAX_HAND
from ladder_store import sha,encode
RANK=12
LAYERS={'att':'encoder.layers.5.self_attn:in_proj_weight','out':'encoder.layers.5.self_attn.out_proj:weight',
 'exp':'encoder.layers.5.linear1:weight','con':'encoder.layers.5.linear2:weight','score':'op_score.0:weight',
 'target':'op_tgt:weight','query':'ptr_q0.0:weight','keys':'ptr_k:weight','value':'value.0:weight'}
FILES=['ladder_finetune.py','ladder_checked.py','ladder_disable.py','ladder_e.py','ladder_ov.py','ladder_search.py','ladder_market.py','az_campaign.py','az_look.py','az_tape.py','ladder_policy.py']
def stamp():return {k:sig(ROOT/k) for k in FILES}
def split(m,d):
 path,arg=d.split(':');return m.get_submodule(path),arg
class Adder(nn.Module):
 def __init__(self,wt,r):
  super().__init__();o,i=wt.shape;self.A=nn.Parameter(torch.randn(r,i)*i**-.5);self.B=nn.Parameter(torch.zeros(o,r));self.scale=1.
 def forward(self,w):return w+(self.B@self.A)*self.scale
def unpack(data):
 if not data:return {}
 with np.load(io.BytesIO(base64.b64decode(data)),allow_pickle=False) as x:
  return {k:torch.from_numpy(x[k].astype(np.float32,copy=True)) for k in x.files}
def pack(params):
 buf=io.BytesIO();np.savez_compressed(buf,**{k:t.detach().cpu().numpy() for k,t in params.items()})
 return base64.b64encode(buf.getvalue()).decode('ascii')
def learnmodel(config):
 m,c=init_model(5);m.eval();m.requires_grad_(False);m.encoder.layers[-1].dropout1.p=0;m.encoder.layers[-1].dropout2.p=0
 saved=unpack(config.get('lowrank'));par={}
 with torch.random.fork_rng():
  torch.manual_seed(190711)
  for tag,key in LAYERS.items():
   layer,name=split(m,key);v=Adder(getattr(layer,name),RANK)
   parametrize.register_parametrization(layer,name,v)
   for short,t in v.named_parameters():
    k=tag+'.'+short;par[k]=t
    if saved:t.data.copy_(saved[k])
 for k in ['op_score.2.weight','op_score.2.bias','ptr_stop.weight','value.2.weight','value.2.bias','out_norm.weight','out_norm.bias']:
  nm,field=k.rsplit('.',1);t=getattr(m.get_submodule(nm),field);t.requires_grad_(True);par[k]=t
  if saved:t.data.copy_(saved[k])
 # Compile *only* the unchanged prefix for gradient training. Last layer stays differentiable.
 enc=m.encoder
 class LastBlock(nn.Module):
  def __init__(self):
   super().__init__();layers=enc.layers
   self.pre=OVEncoder(nn.ModuleDict({'layers':nn.ModuleList(list(layers[:-1]))}),'az02-policy-prefix5')
   self.last=layers[-1]
  def forward(self,x,src_key_padding_mask=None,**_):
   with torch.no_grad():h=self.pre(x,src_key_padding_mask=src_key_padding_mask)
   return self.last(h,src_key_padding_mask=src_key_padding_mask)
 m.encoder=LastBlock()
 return m,c,par
def deploy(config):
 from antezero_agent.runtime import load_model
 torch.set_num_threads(4);assert sig(WEIGHTS)==SHA
 m,c,_=load_model(WEIGHTS,'cpu');m.eval();h=unpack(config.get('lowrank'))
 key='a020p'
 if h:
  with torch.no_grad():
   for tag,keypath in LAYERS.items():
    layer,name=split(m,keypath);getattr(layer,name).add_(h[tag+'.B']@h[tag+'.A'])
   for k,t in h.items():
    if k.endswith(('.A','.B')):continue
    path,field=k.rsplit('.',1);getattr(m.get_submodule(path),field).copy_(t)
  key='lr6-'+hashlib.sha256(config['lowrank'].encode()).hexdigest()[:24]
 m.encoder=OVEncoder(m.encoder,key)
 return m,c
def make_config(parent,n=4):
 p=read(parent);assert p['backbone']==SHA and n in range(4,9)
 if n!=4:
  receipt=ROOT/'.runtime/ladder_private'/f'stake-{n-1}'/'frozen'
  assert (receipt/'receipt.json').exists() and Path(parent).read_bytes()==(receipt/'next/model').read_bytes()
 return {**p,'code':stamp(),'algorithm':'L6PPO','previous_file':sig(parent),'stake':n,'lowrank':p.get('lowrank',''),'guard':24,'level':1,'look':3,'market':2,'engine':sig(az.__file__)}
def obs_from(e,idx):
 T=max(e.n_tokens[idx]);O=max(e.n_ops[idx])
 ts={}
 for k in ('tok_i','tok_f','glob_i','glob_f','ops','ops_f','n_ops','n_tokens','n_hand'):
  ar=np.asarray(getattr(e,k));ar=ar[:,:T] if k in ('tok_i','tok_f') else ar[:,:O] if k in ('ops','ops_f') else ar
  ts[k]=torch.as_tensor(ar[idx],dtype=torch.float32 if k.endswith('_f') else torch.long)
 return Obs(**ts)
def detach_row(o,r):
 n=int(o.n_ops[r]);t=int(o.n_tokens[r])
 def get(k,e=None):
  x=getattr(o,k)[r];x=x[:e] if e is not None else x
  return x.numpy().astype(np.float16 if k.endswith('_f') else np.int32,copy=True) if x.ndim else int(x)
 return (get('tok_i',t),get('tok_f',t),get('glob_i'),get('glob_f'),get('ops',n),get('ops_f',n),n,t,get('n_hand'))
def batch(ds):
 n=len(ds);T=max(d[7] for d in ds);O=max(d[6] for d in ds)
 ret=[]
 for i in range(9):
  if i in (0,1,4,5):
   v=np.zeros((n,T if i<2 else O,ds[0][i].shape[-1]),np.float32 if i in (1,5) else np.int64)
   for j,d in enumerate(ds):v[j,:len(d[i])]=d[i]
  else:v=np.asarray([d[i] for d in ds],dtype=np.float32 if i==3 else np.int64)
  ret.append(torch.from_numpy(v))
 return Obs(*ret)
class Specialist(Actor):
 def __init__(self,w,model,train,rng,look=0,*,config,net):
  self.base=model;self.wrap=Wrap(model,net,config);super().__init__(w,self.wrap,train,rng,look=0);self.p=config
  if look:
   self.look=SurvivalLook(model,torch.load(WEIGHTS,map_location='cpu',weights_only=True),look,config['market'])
 def __del__(self):
  if hasattr(self,'wrap'):self.wrap.hk.remove()
 @torch.inference_mode()
 def act(self,e,active):
  if not self.train:return super().act(e,active)
  B=e.num_envs;ops=np.zeros(B,np.int32);cards=np.zeros(B,np.uint32);dst=np.zeros(B,np.int32)
  ori=np.asarray(e.ops);idx=np.flatnonzero(active&((np.asarray(e.n_ops)!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0)))
  for i in np.flatnonzero(~active):
   r=ori[i,0];mask=int(r[5])&0xffffffff;allow=int(r[4])&0xffffffff
   while mask.bit_count()<r[2] and allow&~mask:rest=allow&~mask;mask|=rest&-rest
   cards[i]=mask
   if r[6]>1 and r[7]==0:dst[i]=1
  info={}
  if not len(idx):return ops,cards,dst,info
  o=obs_from(e,idx);T=o.tok_i.shape[1];O=o.ops.shape[1]
  # Save old backbone logits from before the learned/strategic residual; used as a constant
  # prior in the proximal update. Does not see the action or its outcome.
  saved=[]
  hook=self.base.op_score.register_forward_hook(lambda m,i,out:saved.append(out.squeeze(-1).detach()))
  try:cls,tok,oe,lg=self.wrap.encode(o,T=T,O=O)
  finally:hook.remove()
  L=lg+torch.from_numpy(features(o)@self.w);off=L-saved[0]
  # Temper only the op distribution. Pointer uses the exact (untempered) masked softmax.
  l=(L/.80).log_softmax(-1);P=l.exp().numpy()
  ix=(self.rng.random(len(idx))[:,None]>np.cumsum(P,axis=1)).sum(1)
  ix=np.minimum(ix,o.n_ops.numpy()-1);op=torch.from_numpy(ix);ar=torch.arange(len(op));row=o.ops[ar,op];oa=oe[ar,op]
  seq=torch.full((len(op),5),-1,dtype=torch.long);cm=torch.zeros(len(op),dtype=torch.long);dest=torch.zeros_like(cm)
  cp=torch.zeros(len(op));dp=torch.zeros(len(op));en=cp.clone()
  def draw(lg):
   c=lg.softmax(-1).cumsum(-1);return (torch.from_numpy(self.rng.random(len(lg))).float()[:,None]>c).sum(-1).clamp_max(lg.shape[1]-1)
  sub=torch.where((row[:,3]>0)&(row[:,4]!=row[:,5]))[0]
  if len(sub):
   cm[sub],seq[sub],cp[sub],en[sub]=self.base._card_steps(cls[sub],tok[sub],oa[sub],row[sub],o.n_hand[sub],lambda s,lg,mask:draw(lg))
  sub=torch.where(row[:,6]>0)[0]
  if len(sub):
   dest[sub],dp[sub],_=self.base._dest(cls[sub],tok[sub],oa[sub],o.ops_f[ar,op,6][sub],row[sub],seq[sub],lambda lg,mask:draw(lg))
  ops[idx]=ix;cards[idx]=cm.numpy().astype(np.uint32);dst[idx]=dest.numpy()
  lp=l[ar,op]+cp+dp;pv=self.base.value(cls).flatten().clamp(0,1.25).numpy()
  entropy=(-(l.exp()*l).sum(-1)+en).numpy()
  for r,slot in enumerate(idx):
   if entropy[r]<.028:continue
   ph=int(o.glob_i[r,0]);rate=(.74 if ph in (0,2,3) else .38)
   if self.rng.random()>rate:continue
   n=int(o.n_ops[r]);info[slot]=(detach_row(o,r),off[r,:n].numpy().astype(np.float16),int(ix[r]),seq[r].numpy().copy(),int(dest[r]),float(lp[r]),float(pv[r]))
  return ops,cards,dst,info
def play(m,c,p,ss,training,randomkey,batch_size,look=None):
 d=Delta();d.restore(p['delta']);d.eval()
 return run(m,c,ss,p['w'],5 if training else p['guard'],1,batch_size,training,randomkey,0 if training else p['look'] if look is None else look,not training,stake=p['stake'],actor_cls=Specialist,actor_kw=dict(config=p,net=d),skip=True)
def optimizer_data(tr,rr):
 allrows=[];prior={};aux=.55;cnt=0
 for ep,r in zip(tr,rr):
  assert r['win']==r['ret'][0];st=[];cur=None;rw=0.
  for ante,ph,x,parts in ep:
   if x is not None:
    if cur is not None:st.append((cur,rw))
    cur=x;rw=0.
   rw+=parts[0]+aux*sum(parts[1:])
  if cur is not None:st.append((cur,rw))
  G=0;A=0;Vnext=0
  for x,re in reversed(st):
   G+=re;v=x[-1];A=re+Vnext-v+.93*A;Vnext=v
   allrows.append((x,.70*A+.30*(G-v),G))
 return allrows
def update(m,params,opt,data,roundid,budget=8200):
 rng=np.random.default_rng(402700+roundid);N=len(data);selected=rng.permutation(N)[:budget]
 A=np.array([v[1] for v in data],np.float32);A=np.clip((A-A.mean())/(A.std()+1e-5),-4,4)
 losses=[];drifts=[];nstep=0
 # Fused eval kernels bypass parametrizations' gradients: use the differentiable MHA path only in training.
 torch.backends.mha.set_fastpath_enabled(False)
 for off in range(0,len(selected),54):
  ix=selected[off:off+54];xs=[data[i][0] for i in ix];o=batch([x[0] for x in xs]);B=len(ix);T=o.tok_i.shape[1];O=o.ops.shape[1]
  b=torch.zeros((B,O))
  for r,x in enumerate(xs):b[r,:len(x[1])]=torch.from_numpy(x[1])
  op=torch.tensor([x[2] for x in xs]);seq=torch.from_numpy(np.stack([x[3] for x in xs]));dst=torch.tensor([x[4] for x in xs])
  prev=torch.tensor([x[5] for x in xs]);g=torch.tensor([data[i][2] for i in ix],dtype=torch.float32);adv=torch.from_numpy(A[ix])
  cls,tok,oe,lg=m.encode(o,T=T,O=O);ep=(cls,tok,oe,(lg+b)/.80)
  lp,ent,v=m.evaluate(o,op,seq,dst,T=T,O=O,enc=ep)
  shift=(lp-prev).clamp(-6,6);ratio=shift.exp()
  policy=-torch.minimum(ratio*adv,ratio.clamp(.83,1.17)*adv).mean();v_loss=torch.nn.functional.smooth_l1_loss(v,g)
  loss=policy+.32*v_loss+.09*(shift**2).mean()-.0012*ent.mean()
  assert torch.isfinite(loss),('nonfinite',roundid,off)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(list(params.values()),.8);opt.step();nstep+=1
  losses.append(float(loss.detach()));drifts.append(float((shift.detach().square()).mean()))
 torch.backends.mha.set_fastpath_enabled(True)
 return dict(positions=N,used=len(selected),updates=nstep,loss=float(np.mean(losses)),rms_logp_drift=float(np.mean(drifts)**.5))
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--stake',type=int,default=4);q.add_argument('--tag',required=True);q.add_argument('--lo',type=int,default=0);q.add_argument('--hi',type=int,default=1);q.add_argument('--n',type=int,default=192);q.add_argument('--batch',type=int,default=64);q.add_argument('--lr',type=float,default=.00038);q.add_argument('--budget',type=int,default=7000);q.add_argument('--look',type=int,default=None)
 a=q.parse_args();d=ROOT/'runs/ladder'/a.out
 if a.verb=='dev':
  p=read(a.p);assert p['algorithm']=='L6PPO' and p['code']==stamp() and p['engine']==sig(az.__file__)
  d.mkdir(exist_ok=False,parents=True);ss=seeds(a.tag,a.n);write(d/'plan.json',dict(model_sha256=sha(encode(p)),seeds=ss,look=a.look))
  m,c=deploy(p);st=time.monotonic();rr,_=play(m,c,p,ss,False,0,a.batch,a.look);write(d/'games01.json',rr);write(d/'summary.json',summ(rr));print('DEV',summ(rr),'seconds',round(time.monotonic()-st,1),flush=True);return
 assert a.hi>a.lo>=0
 if a.lo==0:
  p=make_config(a.p,a.stake);d.mkdir(exist_ok=False,parents=True);write(d/'plan.json',dict(parent=sig(a.p),tag=a.tag,n=a.n,lr=a.lr,budget=a.budget,architecture=LAYERS,rank=RANK));write(d/'input.json',p)
 else:
  p=read(d/f'candidate{a.lo:02}.json');prev=read(d/'plan.json');assert prev['tag']==a.tag and prev['n']==a.n and prev['parent']==sig(a.p)
 assert p['code']==stamp() and not (d/f'candidate{a.lo+1:02}.json').exists()
 m,c,par=learnmodel(p);opt=torch.optim.AdamW(par.values(),lr=a.lr,weight_decay=.004)
 if a.lo:opt.load_state_dict(torch.load(d/f'opt{a.lo:02}.pt',weights_only=True))
 for i in range(a.lo,a.hi):
  pg,c=deploy(p);st=time.monotonic();rr,tr=play(pg,c,p,seeds(a.tag,a.n,i*a.n),True,59150+i,a.batch);del pg
  dt=time.monotonic()-st;data=optimizer_data(tr,rr)
  stats=update(m,par,opt,data,i,a.budget);p={**p,'lowrank':pack(par),'training':dict(run=a.out,round=i+1,episodes=(i+1)*a.n,updated_parameters=sum(t.numel() for t in par.values()))}
  write(d/f'games{i+1:02}.json',rr);write(d/f'candidate{i+1:02}.json',p);torch.save(opt.state_dict(),d/f'opt{i+1:02}.pt')
  s={**summ(rr),**stats,'generate_s':round(dt,1),'seconds':round(time.monotonic()-st,1)};write(d/f'summary{i+1:02}.json',s);print('TRAIN',i+1,s,flush=True)
if __name__=='__main__':main()
