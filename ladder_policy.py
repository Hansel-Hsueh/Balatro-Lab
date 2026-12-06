"""A deck-conditioned residual actor. Only masked observation, not private game state, enters the head."""
import numpy as np, torch, math
from pathlib import Path
from az_campaign import Actor,features,K,WEIGHTS
import antezero_sim as az
R=96; C=az.N_CENTERS; P=R+C+64
class NetAdapter:
 def __init__(self,base,extra,mode):
  self.base=base;self.extra=np.asarray(extra,np.float32);self.mode=mode
  self.proj=np.random.default_rng(137303).normal(0,1/16,(256,R)).astype(np.float32)
  self.ctx=np.random.default_rng(820911).normal(0,1/16,(256,R)).astype(np.float32)
  self.last=None
 def __getattr__(self,x):return getattr(self.base,x)
 def encode(self,o,T=None,O=None):
  cls,tok,oe,l=self.base.encode(o,T=T,O=O);N=l.shape[1];op=o.ops[:,:N].numpy();k=op[:,:,0];ar=np.arange(len(k))[:,None]
  ix=op[:,:,1].clip(0,o.tok_i.shape[1]-1);tf=o.tok_f.numpy()[ar,ix]; ti=o.tok_i.numpy()[ar,ix]
  mac=np.isin(k,[5,6,7,8,9,10,11,12,13,15,16]);buy=np.isin(k,[8,9,15]);f=o.glob_f.numpy()
  ra=np.tanh(np.asarray(oe)@self.proj)*(.75+.45*np.tanh(cls.numpy()@self.ctx))[:,None,:];ra*=np.where(mac,1,.42)[:,:,None]
  centers=ti[:,:,1].clip(0,C-1)
  cx=np.zeros((len(k),N,64),np.float32);m=f[:,7,None];a=f[:,0,None];owned=f[:,11,None];hp=f[:,5,None];disc=f[:,6,None]
  jt=ti[:,:,0]==2;shopJ=(ti[:,:,0]==4)
  peak=np.clip(tf[:,:,26],-2,2);target=np.clip(tf[:,:,27],0,4);foil=(ti[:,:,5]!=0)
  for co,kind in enumerate((4,6,7,8,9,10,11,12,13,15,16,17,21)):
   active=k==kind
   for j,val in enumerate((np.clip((m-.7)*1.5,-1.,2.),a,owned,1-np.minimum(1,hp))):cx[:,:,co*4+j]=active*val
  cx[:,:,52]=buy*peak;cx[:,:,53]=buy*target;cx[:,:,54]=buy*tf[:,:,15];cx[:,:,55]=(k==6)*(-peak)
  cx[:,:,56]=buy*peak*(a+.45);cx[:,:,57]=buy*peak*(1.2-owned);cx[:,:,58]=(k==12)*np.maximum(0,m-1).clip(0,2)
  cx[:,:,59]=(k==21)*np.clip(o.ops_f[:,:N,1].numpy(),0,1);cx[:,:,60]=(k==4)*disc;cx[:,:,61]=(k==8)*shopJ*foil
  cx[:,:,62]=(k==11)*np.maximum(0,1-owned);cx[:,:,63]=np.isin(k,[11,12])*(a>.7)*(m>.7)
  ext=self.extra;go=ra@ext[:R]+ext[R:R+C][centers]*np.where(buy,1,np.where(k==6,-.6,0))+cx@ext[R+C:]
  # The base policy never had skips. Supply explicit skip priors from public tag/ante/cash only.
  prior=l.numpy().copy()
  for i in np.flatnonzero((k==1).any(1)):
   ji=int(np.argmax(k[i]==1)); js=int(np.argmax(k[i]==0))
   # Resolve the available tag from the selected blind token.
   # If voucher rewinds ante don't infer an extra economic bonus.
   typ=int(o.glob_i[i,5]);big=int(o.glob_i[i,6]);an=float(f[i,0])*8
   # Token slot 0/1 with status Select (.see public blind tokens); use the actual SELECT token.
   ss=NetAdapter.selected_tag(o,i,typ,big)
   early=an<=2;cash=f[i,7]*25
   b=-14.
   if self.mode>=1:
    if ss==7 and an<=3 and cash<39:b=1.5
    elif ss==24 and cash>=22 and cash<69:b=1.35
    elif ss==13 and early and owned[i,0]<.61:b=.70
    elif ss==4 and early and owned[i,0]<.41:b=.57
    elif ss==20 and cash>=27 and an>=4:b=.35
    elif ss==17 and an<4 and cash<9:b=.25
    elif ss==3 and an>=3 and owned[i,0]>=.79:b=.27
   prior[i,ji]=prior[i,js]+b
  out=torch.from_numpy((prior+go).astype(np.float32,copy=False))
  self.last=(ra,centers,cx,k,buy,np.asarray(out),o)
  return cls,tok,oe,out
 @staticmethod
 def selected_tag(o,i,small,big):
  zones=o.tok_i[i,:,0].numpy()
  ix=np.flatnonzero(zones==9)
  # encode.rs blind_tokens: float column 2 is status == Select.
  if len(ix)>=3:
   f=o.tok_f[i,ix].numpy()
   if f[1,2]>.5:return big
  return small
class Specialist(Actor):
 def __init__(self,w,model,train,rng,look=0,extra=None,mode=1,more=False,macro=None):
  self.core=NetAdapter(model,extra if extra is not None else np.zeros(P),mode)
  super().__init__(w,self.core,train,rng,look=look)
  self.more=more
 def act(self,env,active):
  self.core.last=None
  op,card,dest,grad=super().act(env,active)
  if self.train and self.core.last is not None:
   a,cent,cx,k,buy,L,o=self.core.last
   F=features(o);z=L+F@self.w;z=(z-z.max(axis=1,keepdims=True))/.85;p=np.exp(np.maximum(-80,z));p*=np.arange(k.shape[1])[None,:]<o.n_ops.numpy()[:,None];p/=p.sum(axis=1,keepdims=True)
   ore=np.asarray(env.ops);nops=np.asarray(env.n_ops);idx=np.flatnonzero(active&((nops!=1)|(ore[:,0,2]>0)|(ore[:,0,6]>0)))
   for row,ei in enumerate(idx):
    if ei not in grad:continue
    o0=int(op[ei]);ds=-p[row].copy();ds[o0]+=1;ds/=.85
    delta=np.empty(P,np.float32);delta[:R]=ds@a[row];delta[R+C:]=ds@cx[row]
    delta[R:R+C]=np.bincount(cent[row],weights=ds*np.where(buy[row],1,np.where(k[row]==6,-.6,0)),minlength=C)
    grad[ei]=np.concatenate((grad[ei],delta))
  return op,card,dest,grad
