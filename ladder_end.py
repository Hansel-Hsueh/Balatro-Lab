"""Endgame curriculum/search. Searches the real objective on independent worlds rather
than total chips; never unshuffles the actual run or rolls its future forward."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import copy,torch,numpy as np
from collections import Counter
from ladder_e import EG,Delta,init,make,ROOT,read,write,seeds,summ,az,sig,SHA,WEIGHTS
from ladder_sim import run
from ladder_tree import Teacher,flat,code,decode_root
from ladder_ov import OVEncoder
from ladder_store import Store,encode,sha,verdict
from pathlib import Path
import argparse,time,json
FILES=['ladder_end.py','ladder_e.py','ladder_sim.py','ladder_market.py','ladder_search.py','ladder_ov.py','ladder_tree.py','ladder_policy.py','az_campaign.py','az_tape.py','az_look.py']
def stamp():return {f:sig(ROOT/f) for f in FILES}
class Sentinel(Teacher):
 def enc(self,g):
  # Faster deterministic continuation policy on imagined states. Never used for the game's real action.
  d=g.encode(4 if g.phase=='round' else 0,False,True,False)
  d['_k']=int((d['ops'][:int(d['n_ops']),0]==21).sum());return d
 def choose_end(self,g,d,choices,tag):
  ww=self.worlds(g,self.eg_gate,'LAD-END-G'+tag);base=choices[0][1]
  root,ok=self.branch(ww,[base])
  if not ok:return choices[0]
  for w in root:w.allow_skip=False
  out=yield from self.rollout(root,'endgate',True);b=sum(r[0] for r in out)
  if b==len(ww):return choices[0]
  names=[c for _,c in choices[1:]]
  ws,ok=self.branch(ww,names)
  if not ok:return choices[0]
  for w in ws:w.allow_skip=False
  out=yield from self.rollout(ws,'endtry',True);scores=[sum(r[0] for r in out[j*len(ww):(j+1)*len(ww)]) for j in range(len(ok))]
  best=int(np.argmax(scores))
  if scores[best]<=b:return choices[0]
  two=[base,ok[best]];w2=self.worlds(g,self.eg_final,'LAD-END-F'+tag);w2a,ok=self.branch(w2,two)
  if ok!=two:return choices[0]
  for w in w2a:w.allow_skip=False
  out=yield from self.rollout(w2a,'endfinal',True)
  gain=sum(r[0] for r in out[len(w2):])-sum(r[0] for r in out[:len(w2)])
  if gain>=max(2,int(.14*len(w2))):
   return next((r for r in choices if r[1]==two[1]),choices[0])
  return choices[0]
class Last(EG):
 def __init__(self,w,model,train,rng,look=0,*,net,config,cfg):
  super().__init__(w,model,train,rng,look=look,net=net,config=config)
  t=config['search'];self.ts=Sentinel(model,cfg,'cpu',gate=4,final=9,keep=2,samples=0,threads=5,chunk=96,cap=360,endgame=True,
                                     eg_gate=t['gate'],eg_final=t['confirm'],eg_keep=1,eg_min_ante=t['from'])
  self.conf=config;self.fired=0;self.changed=0;self.stamps={};self.ts.changes=0;self.viter=0
 def __del__(self):
  if hasattr(self,'ts'):self.ts.pool.shutdown()
  super().__del__()
 @torch.inference_mode()
 def act(self,e,live):
  op,cm,de,gr=super().act(e,live)
  if self.train:return op,cm,de,gr
  self.viter+=1;gens=[]
  def job(i,g,d,choices,tag):
   ans=yield from self.ts.choose_end(g,d,choices,tag);return i,d,choices[0],ans
  def tactics(i,g,d,act,tag):
   ans=yield from self.ts.decide_small(g,d,act,tag);return i,d,(None,act),(None,ans)
  for ix in np.flatnonzero(live):
   i=int(ix);f=e.glob_f[i];an=round(float(f[0])*8);t=self.conf['search']
   if an<t['from']:continue
   d=flat(e,i);ph=int(d['glob_i'][0]);sel=int(op[i]);ops=d['ops'];ki=int(ops[sel,0]);rnd=round(float(f[1])*24);bal=round(float(f[7])*25)
   if ph==1:
    if an!=8 or not f[29] or ki not in (3,4,21) or not d['_k'] or d['ops_f'][0,2]>.93 or d['ops_f'][0,1]*f[5]*5>1.3:continue
    g=e.game(i);ac=code(g,d,sel,int(cm[i]),int(de[i]));tag=f'{rnd}:{an}:{round(f[21]*4)}:{round(f[22]*4)}'
    gens.append(tactics(i,g,d,ac,'T'+tag));continue
   if ph not in (0,2,3) or ki not in (0,1,2,8,9,10,11,12,13,15,16):continue
   if ops[sel,3] or ops[sel,6]:continue
   if ph==2 and ki!=13:continue
   if ph in (0,2) and float(f[156])>1.85 and float(f[159])>2.15:continue
   if ph==3 and an!=8:continue
   mark=(an,rnd,ph,round(bal/8))
   if self.stamps.get(i)==mark:continue
   if ph==0:alts=[j for j in range(len(ops)) if ops[j,0] in (0,1,2) and j!=sel]
   elif ph==2:
    cand=[(j,int(q[0]),int(q[1])) for j,q in enumerate(ops) if q[0] in (8,9,10,11,12) and not q[3]]
    if not cand:continue
    # Include a reroll and a genuine immediate purchase; compare to keeping the bank.
    rank=lambda q: (1 if q[1]==12 else 0)+(.45 if q[1]==11 else 0)+(float(d['tok_f'][q[2],26]) if q[2]>=0 else 0)
    alts=[q[0] for q in sorted(cand,key=rank,reverse=True)[:2]]
   else:
    alts=sorted([j for j,q in enumerate(ops) if int(q[0])==15 and not q[3] and j!=sel],key=lambda j:-float(d['tok_f'][ops[j,1],26]))[:2]
   if not alts:continue
   self.stamps[i]=mark;g=e.game(i);root=code(g,d,sel,int(cm[i]),int(de[i]));choices=[(sel,root)]
   for j in alts:
    ac=code(g,d,j,0,0)
    if ac is not None:choices.append((j,ac))
   if len(choices)>1:
    tag='E'+f'{an}:{rnd}:{bal}:{ph}:{len(ops)}';gens.append(job(i,g,d,choices,tag))
  if gens:
   self.fired+=len(gens)
   for i,d,base,res in self.ts.run(gens):
    if res[1]!=base[1]:
     self.changed+=1
     if res[0] is None:op[i],cm[i],de[i]=decode_root(d,res[1],op[i],cm[i],de[i])
     else:op[i],cm[i],de[i]=res[0],0,0
  return op,cm,de,gr
def rollout(m,c,p,net,ss,batch):
 return run(m,c,ss,p['w'],p['guard'],p['level'],batch,False,0,p['look'],True,stake=p['stake'],actor_cls=Last,actor_kw=dict(net=net,config=p,cfg=c),skip=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--p',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seed',required=True);ap.add_argument('--n',type=int,default=40);ap.add_argument('--batch',type=int,default=32);ap.add_argument('--stage',type=int,default=8);ap.add_argument('--gate',type=int,default=4);ap.add_argument('--confirm',type=int,default=8)
 a=ap.parse_args();out=ROOT/'runs/ladder'/a.out;out.mkdir(exist_ok=False,parents=True)
 p=read(a.p);p=dict(p,algorithm='endgame-supervisor',end_code=stamp(),search={'gate':a.gate,'confirm':a.confirm,'from':a.stage});write(out/'candidate.json',p)
 m,c=init();net=Delta();net.restore(p['delta']);net.eval();t=time.monotonic();rs,_=rollout(m,c,p,net,seeds(a.seed,a.n),a.batch)
 write(out/'games01.json',rs);write(out/'summary.json',summ(rs));print('dev',summ(rs),'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
