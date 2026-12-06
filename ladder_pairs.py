"""Matched counterfactual macro policy iteration, training seeds only. No official panel is input."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch,numpy as np,json,time,argparse,random
from collections import Counter
from pathlib import Path
from ladder_e import EG,Delta,init,ROOT,read,write,make,seeds,signature,D,az
from az_campaign import make_env,features
def env(c,b,s):
 return make_env(c,num_envs=b,seed=815698,backs=['b_plasma'],stakes=[s],endless=False,max_ante=8,threads=4,snapshot_prob=0.,practice_prob=0.,order_label_rate=0.,allow_skip=True)
def sample(m,c,p,ncase,seed):
 net=Delta();net.restore(p['delta']);net.eval()
 B=36;e=env(c,B,p['stake']);rs=np.random.default_rng(seed);ss=seeds(f'MACRO-COLLECT-{seed}',2000)
 e.set_seeds(list(range(B)),ss[:B]);pos=B;slot=[i for i in range(B)]
 actor=EG(p['w'],m,False,rs,net=net,config=p)
 used=Counter();cases=[];roundseen=set();gmeta=[]
 for step in range(4600):
  active=np.ones(B,bool);ops,cm,de,_=actor.act(e,active)
  if actor.wrap.last is not None:
   X,ids,prior,table,o=actor.wrap.last;ori=np.asarray(e.ops);nops=np.asarray(e.n_ops);idx=np.flatnonzero((nops!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0))
   prior=prior.numpy()+features(o)@actor.w;L=table.numpy()+features(o)@actor.w
   for i,slot_id in enumerate(idx):
    sid=slot[slot_id];f=o.glob_f[i];a=round(float(f[0])*8);rnd=round(float(f[1])*24);ui=int(ops[slot_id]);n=int(o.n_ops[i]);kind=o.ops[i,:n,0].numpy();k=kind[ui]
    if int(o.glob_i[i,0]) not in (2,3) or k not in (6,8,9,10,11,12,13,15,16) or int(o.ops[i,ui,3])>0:continue
    section=0 if a<3 else 1 if a<6 else 2
    if len(cases)>=ncase or (sid,section) in roundseen or used[section]>=int(ncase*.43) or rs.random()>.13:continue
    eligible=[j for j in range(n) if j!=ui and kind[j] in (6,8,9,10,11,12,13,15,16) and o.ops[i,j,3]==0 and o.ops[i,j,6]==0 and L[i,ui]-L[i,j]<7.0]
    if not eligible:continue
    # Draw a serious competitor (sometimes a macro operation the prior undervalued).
    merit=L[i,eligible]-L[i,ui];bid=np.zeros(len(eligible))
    for jj,j in enumerate(eligible):
     ti=int(o.ops[i,j,1]);gain=float(o.tok_f[i,ti,26]) if ti>=0 else 0
     if kind[j] in (8,9,15):bid[jj]=np.clip(gain,0,2)
     if kind[j]==12 and float(f[7])>.6 and float(f[159])<1.15:bid[jj]=1.6
    l=(merit+bid)/1.8;q=np.exp(l-l.max());alt=eligible[int(rs.choice(len(eligible),p=q/q.sum()))]
    g=e.game(int(slot_id));codes=[g.factored_to_code(int(j),0,0,0) for j in (ui,alt)]
    if None in codes or codes[0]==codes[1]:continue
    cases.append((g,codes,X[i,[ui,alt]].detach().numpy().copy(),ids[i,[ui,alt]].numpy().copy(),prior[i,[ui,alt]].copy()))
    gmeta.append(dict(training_seed=ss[sid],ante=a,round=rnd,choices=codes));roundseen.add((sid,section));used[section]+=1
  if len(cases)>=ncase:break
  _,done,_=e.step(ops,cm,de);e.pop_episodes();ii=np.where(done)[0].tolist()
  if ii:
   e.set_seeds(ii,ss[pos:pos+len(ii)])
   for k,i in enumerate(ii):slot[i]=pos+k
   pos+=len(ii)
 assert len(cases)==ncase
 print('cases',len(cases),'training starting games',pos,'by stage',used,flush=True)
 actor.wrap.hk.remove();return cases,gmeta
def one_batch(m,c,p,net,jobs,rs):
 e=env(c,len(jobs),p['stake']);actor=EG(p['w'],m,False,rs,net=net,config=p);active=np.ones(len(jobs),bool);out={}
 for i,(idx,k,j,w,origin) in enumerate(jobs):
  if w.is_terminal():
   out[(idx,k,j)]=float(w.run_won);active[i]=False
  else:e.set_game(i,w)
 for st in range(900):
  if not active.any():break
  op,ca,dt,_=actor.act(e,active)
  op0=np.asarray(e.guard_moves(op.tolist(),ca.tolist(),dt.tolist(),3,3),np.int64);_,done,tr=e.step(op0[:,0].astype(np.int32),op0[:,1].astype(np.uint32),op0[:,2].astype(np.int32));aud=np.asarray(e.audit_last())
  eps={x[0]:x for x in e.pop_episodes()}
  for i in np.flatnonzero(active&done):
   idx,k,j,w,origin=jobs[i];v=aud[i];win=bool(v[9]);strict=bool(v[0]==8 and v[1]==1 and v[2] and v[5]>8 and v[6]==4 and v[10] and v[12] and v[13]==v[14]+1 and (v[7]>=v[3] or v[11] and v[7]>=v[3]*.25))
   assert strict==win==bool(eps[i][5]) and not tr[i]
   out[(idx,k,j)]=float(win)+.12*np.clip((v[13]-origin)/24,0,1);active[i]=False
 if active.any():raise ValueError('training rollout not terminal')
 actor.wrap.hk.remove()
 return out
def fit(p,data,seed):
 torch.manual_seed(seed);net=Delta();net.restore(p['delta']);before=Delta();before.restore(p['delta']);before.eval()
 X=torch.tensor(np.stack([x['x'] for x in data]),dtype=torch.float32);ids=torch.tensor(np.stack([x['ids'] for x in data]),dtype=torch.long)
 pri=torch.tensor(np.stack([x['prior'] for x in data]),dtype=torch.float32)
 # Use paired return difference. Drawn worlds with opposite outcomes provide the strongest labels.
 dv=torch.tensor([np.mean(np.subtract(x['r1'],x['r0'])) for x in data],dtype=torch.float32)
 with torch.no_grad():ref=before(X,ids)
 y=(.5+dv*1.55).clamp(.03,.97);weight=(.12+dv.abs()*2.5).clamp(max=1.2)
 opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.005);nt=len(data)*4//5
 for t in range(170):
  ii=torch.randint(nt,(min(48,nt),));new=net(X[ii],ids[ii]);d=new+pri[ii]
  gap=d[:,1]-d[:,0];loss=(weight[ii]*torch.nn.functional.binary_cross_entropy_with_logits(gap,y[ii],reduction='none')).mean()+.30*(new-ref[ii]).square().mean()
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
 with torch.no_grad():
  d0=ref+pri;d=net(X,ids)+pri
  def agreement(l,sl):
   x=l[:,1]-l[:,0];w=(dv[sl].abs()>.07);return round(float((x[sl][w].sign()==dv[sl][w].sign()).float().mean()),3) if w.any() else None
  metrics=dict(n=len(data),nontrivial=int((dv.abs()>.07).sum()),train_before=agreement(d0,slice(0,nt)),train_after=agreement(d,slice(0,nt)),held_before=agreement(d0,slice(nt,None)),held_after=agreement(d,slice(nt,None)),mean_shift=float((d-d0).abs().mean()))
 return net.dump(),metrics
def main():
 q=argparse.ArgumentParser();q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--cases',type=int,default=128);q.add_argument('--worlds',type=int,default=4);q.add_argument('--batch',type=int,default=48);q.add_argument('--seed',type=int,default=18294);a=q.parse_args()
 p=read(a.p);assert p['code']==signature() and p['stake']==4
 root=ROOT/'runs/ladder'/a.out;root.mkdir(exist_ok=False,parents=True);write(root/'plan.json',vars(a));m,c=init();t=time.monotonic();cases,meta=sample(m,c,p,a.cases,a.seed);write(root/'cases.json',meta)
 net=Delta();net.restore(p['delta']);net.eval();results={}
 rs=np.random.default_rng(a.seed);jobs=[];total=a.cases*a.worlds*2
 for i,(g,codes,x,ids,pr) in enumerate(cases):
  for k in range(a.worlds):
   state=g.clone();state.resample_hidden(f'pair-{a.seed}-{i}-{k}')
   for j,code in enumerate(codes):
    w=state.clone();w.step(code);jobs.append((i,k,j,w,g.blinds_cleared))
   if len(jobs)>=a.batch:
    results.update(one_batch(m,c,p,net,jobs,rs));jobs=[]
    if len(results)%(4*a.batch)==0:print(len(results),'/',total,'continuations',round(time.monotonic()-t,1),flush=True)
 if jobs:results.update(one_batch(m,c,p,net,jobs,rs))
 data=[dict(x=x,ids=ii,prior=pr,r0=[float(results[i,k,0]) for k in range(a.worlds)],r1=[float(results[i,k,1]) for k in range(a.worlds)]) for i,(_,cs,x,ii,pr) in enumerate(cases)]
 delta,info=fit(p,data,a.seed);write(root/'candidate.json',dict(p,delta=delta,counterfactual=dict(continuations=total,cases=a.cases,run=a.out,seed=a.seed)))
 write(root/'summary.json',dict(info,two_action_continuations=total,seconds=time.monotonic()-t,worlds_per_action=a.worlds))
 write(root/'returns.json',[dict(r0=x['r0'],r1=x['r1']) for x in data]);print(info,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
