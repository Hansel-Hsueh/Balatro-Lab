"""Episode-level paired policy improvement. Tests matched portfolio/economy policies to
terminal state: parameter draws (training only) never observe a seed. Evaluation has ONE option.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,time,math
from pathlib import Path
import numpy as np,torch
from ladder_finetune import deploy,Specialist
from ladder_e import Wrap,Delta
from az_campaign import Actor,az,ROOT,read,write
from az_campaign import sig,seeds,summ,WEIGHTS
from ladder_market import SurvivalLook
from ladder_population import roll
from ladder_lab import law
from ladder_store import Store,sha,encode,verdict
Gnames=[
 'bull stuntman wee castle square runner arrowhead stone hiker ice_cream blue_joker odd_todd banner scary_face wily crafty sly clever devious trousers',
 'bull wee stuntman blueprint brainstorm burnt DNA hologram spare_trousers lucky_cat constellation drivers_license swashbuckler throwback vampire campfire steel_joker canio yorick',
 'business mail rebate parking mime rocket golden satellite cloud_9 to_the_moon gift credit_card reserved_ticket delayed_gratification faceless golden_ticket rough_gem egg rebate mail_in_rebate',
 'dagger green_joker supernova flash square runner ride_the_bus hologram campfire throwback vampire wee red_card trousers castle constellation lucky_cat',
 'blackboard cavendish card_sharp baron steel_joker the_duo duo trio family order tribe acrobat ramen photograph hanging_chad dusk sock_and_buskin baseball ancient blueprint brainstorm glass joker_stencil stencil',
 'blueprint brainstorm mr_bones burglar luchador dna mime trading showman invisible chaos certificate',
 'mercury mars jupiter neptune pluto venus earth saturn uranus planet_x ceres eris black_hole',
]
idmap={k:i for k,i,_ in az.centers()}
FLAGS=np.zeros((az.N_CENTERS,len(Gnames)),np.float32)
for col,names in enumerate(Gnames):
 for k in names.split():
  for prefix in ('j_','c_'):
   ix=idmap.get(prefix+k)
   if ix is not None:FLAGS[ix,col]=1.
D=22
def fingerprint():return {**law(),'ladder_options.py':sig(ROOT/'ladder_options.py'),'ladder_population.py':sig(ROOT/'ladder_population.py')}
def feats(o):
 k=o.ops[:,:,0].numpy();O=k.shape[1];f=o.glob_f.numpy();ti=o.tok_i.numpy();tf=o.tok_f.numpy();ar=np.arange(len(k))[:,None]
 ref=o.ops[:,:,1].numpy().clip(0,ti.shape[1]-1);id=ti[ar,ref,1];v=tf[ar,ref];F=FLAGS[id]
 money=f[:,7,None]*25.;a=f[:,0,None];early=(1-a).clip(.0,1);full=(f[:,11,None]>.80);jm=f[:,11,None];shop=(o.glob_i[:,0,None].numpy()==2)
 cap=f[:,156,None];nxt=f[:,159,None];risk=(1.2-nxt).clip(0,1.2);threat=(1.45-cap).clip(0,1.4)
 buy=((k==8)|(k==15)).astype(np.float32);sell=(k==6);rr=(k==12);ex=(k==13);pack=k==11; use=k==5;prog=buy-.65*sell
 j=(id>=2)&(id<152)
 free=(v[:,:,2]<.11);foil=(ti[ar,ref,5]>0)
 high=(money>25)*np.minimum(2,(money-24).clip(0)/18);low=(money<21)*((22-money).clip(0)/20)
 G=np.zeros((*k.shape,D),np.float32)
 # Continuous budget, scoring/economy split and resource acquisition.
 G[:,:,0]=(rr-.48*ex)*high;G[:,:,1]=(rr-.5*ex)*(money>=9)*risk;G[:,:,2]=(pack-.35*ex)*(money>=7)*(jm<.81)
 G[:,:,3]=((buy*j+.7*pack)-.45*ex)*low*early
 G[:,:,4]=prog*F[:,:,0]*(1.25-.45*a);G[:,:,5]=prog*F[:,:,1];G[:,:,6]=prog*F[:,:,2]*(1-.66*a)
 G[:,:,7]=prog*F[:,:,3]*(1.18-a);G[:,:,8]=prog*F[:,:,4]*(.33+a);G[:,:,9]=prog*F[:,:,5]*(.45+a)
 G[:,:,10]=prog*np.clip(v[:,:,26],-2,2)*(1+.5*risk)
 G[:,:,11]=(buy+.65*(k==9))*F[:,:,6];G[:,:,12]=pack*high
 G[:,:,13]=buy*j*(free+foil.astype(np.float32)*.7)*(1.2-.3*a);G[:,:,14]=sell*full*(1-F[:,:,3])*(1-F[:,:,5])*(money>=7)*threat
 G[:,:,15]=(k==10)*(np.minimum(2,high)+.25);G[:,:,16]=(k==9)*((money>23)*.5+.4)+use*.25
 # Deal-building in a hand: select successful repeatable scores and room to redraw.
 G[:,:,17]=(k==4)*((f[:,6,None]>.19)*.95+.12)*(f[:,21,None]<.26)
 G[:,:,18]=(k==21)*np.clip(o.ops_f[:,:,2].numpy(),0,1);G[:,:,19]=(k==21)*np.clip(o.ops_f[:,:,1].numpy(),0,1)*(1.1-f[:,5,None])
 G[:,:,20]=ex*early*(jm<.61);G[:,:,21]=rr*(money>=14)*(a>.43)*(.75+threat)
 return G
class NetOptions(Wrap):
 def __init__(self,model,net,cfg,opts):super().__init__(model,net,cfg);self.opts=np.asarray(opts,np.float32);self.which=None
 def encode(self,o,T=None,O=None):
  cls,tok,oe,lg=super().encode(o,T,O);raw=feats(o);sel=self.opts[self.which]
  return cls,tok,oe,lg+torch.from_numpy(np.einsum('bod,bd->bo',raw,sel))
class OptionActor(Actor):
 def __init__(self,w,model,train,rng,look=0,*,p,net,opts):
  self.core=NetOptions(model,net,p,opts);super().__init__(w,self.core,False,rng,look=0)
  if look:self.look=SurvivalLook(model,torch.load(WEIGHTS,map_location='cpu',weights_only=True),look,p['market'])
 def set_options(self,ids):self.ids=ids
 def act(self,e,active):
  ori=np.asarray(e.ops);ix=np.flatnonzero(active&((np.asarray(e.n_ops)!=1)|(ori[:,0,2]>0)|(ori[:,0,6]>0)))
  self.core.which=self.ids[ix];return super().act(e,active)
 def __del__(self):
  if hasattr(self,'core'):self.core.hk.remove()
def games(p,m,c,ss,options,oid,batch,train):
 net=Delta();net.restore(p['delta']);net.eval()
 # Same deterministic greedy policy in training and deployment; cheaper tactical guard in population rollouts.
 rows,_=roll(m,c,ss,p['w'],9 if train else p['guard'],1,batch,False,1,0 if train else p['look'],not train,stake=p['stake'],actor_cls=OptionActor,actor_kw=dict(p=p,net=net,opts=options),skip=True,option_ids=np.array(oid))
 return rows
def newp(parent,stake):
 p=read(parent);assert p['stake']==stake
 return {**p,'algorithm':'terminal-option-search','option':p.get('option',[0.]*D),'option_code':fingerprint(),'source_sha':sig(parent)}
def formal(p,m,c,out):
 s=Store(Path(os.environ['APPDATA'])/'Balatro',ROOT/'.runtime/ladder_private');n=p['stake'];d=s.stage(n);blob=encode(p);h=sha(blob)
 if d.exists():
  prev=read(d/'protocol.json')['candidate_sha256'];assert prev!=h and s.gate_count(n,prev)<28;s.retire_failed(n,prev)
 pt=s.start(n,blob);ss=pt['seeds'];known=set(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 for f in (ROOT/'runs/ladder').glob('*/games*.json'):known.update(r['seed'] for r in read(f))
 for f in s.lab.glob('failed-attempts/*/*/protocol.json'):known.update(read(f)['seeds'])
 assert len(ss)==len(set(ss))==40 and not known.intersection(ss)
 write(d/'gate-start.json',dict(candidate=h,seeds=40,rules='no replay for selection, terminal validation and unconditional tape replay'))
 rr=games(p,m,c,ss,[p['option']],[0]*len(ss),40,False);assert len(rr)==40 and {r['seed'] for r in rr}==set(ss)
 for r in rr:
  g=az.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and g.run_won==bool(verdict(r['proof']))==bool(r['win']) and g.chips==r['proof']['score'] and g.ante==r['proof']['after_ante']
 rep=dict(back='b_plasma',stake=n,candidate_sha256=h,games=[dict(r,back='b_plasma',stake=n,candidate_sha256=h,error=False,truncated=False) for r in rr]);write(d/'gate-result.json',rep);write(out/'gate.json',rep);write(out/'summary.json',summ(rr));print('FORMAL',s.gate_count(n,h),'of 40',flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['train','dev','gate']);q.add_argument('--p',required=True);q.add_argument('--out',required=True);q.add_argument('--tag',default='L4-DEV-FIXED-01');q.add_argument('--lo',type=int,default=0);q.add_argument('--hi',type=int,default=1);q.add_argument('--n',type=int,default=28);q.add_argument('--dirs',type=int,default=6);q.add_argument('--batch',type=int,default=96);q.add_argument('--stake',type=int,default=4)
 a=q.parse_args();d=ROOT/'runs/ladder'/a.out
 if a.verb!='train':
  p=read(a.p);assert p['option_code']==fingerprint() and p['engine']==sig(az.__file__);d.mkdir(parents=True,exist_ok=False);write(d/'input.json',p);m,c=deploy(p)
  if a.verb=='gate':return formal(p,m,c,d)
  panel=seeds(a.tag,a.n);write(d/'plan.json',dict(tag=a.tag,seeds=panel,h=sha(encode(p))));t=time.monotonic();rows=games(p,m,c,panel,[p['option']],[0]*a.n,a.batch,False)
  write(d/'games01.json',rows);write(d/'summary.json',summ(rows));print('DEV',summ(rows),'sec',time.monotonic()-t,flush=True);return
 if a.lo==0:
  p=newp(a.p,a.stake);d.mkdir(parents=True,exist_ok=False);write(d/'plan.json',dict(n=a.n,dirs=a.dirs,tag=a.tag,h=sig(a.p)));mom=np.zeros(D);var=np.zeros(D)
 else:
  p=read(d/f'candidate{a.lo:02}.json');z=read(d/f'stats{a.lo:02}.json');mom=np.array(z['mom']);var=np.array(z['var']);assert read(d/'plan.json')==dict(n=a.n,dirs=a.dirs,tag=a.tag,h=sig(a.p))
 assert p['option_code']==fingerprint() and not (d/f'candidate{a.lo+1:02}.json').exists()
 m,c=deploy(p);mu=np.array(p['option']);rng=np.random.default_rng
 for i in range(a.lo,a.hi):
  st=time.monotonic();panel=seeds(a.tag,a.n,i*a.n);rnd=rng(71967+i)
  # Orthogonal mirrored samples around the current option weights; reuse seed only across training options.
  Y=np.linalg.qr(rnd.normal(size=(D,a.dirs)))[0].T*D**.5;sigma=.82/(1+.028*i)
  pop=np.vstack([mu+sigma*Y,mu-sigma*Y,mu[None]]).clip(-3.6,3.6);ss=[];ids=[]
  for seed in panel:
   for id in rnd.permutation(len(pop)):ss.append(seed);ids.append(id)
  rr=games(p,m,c,ss,pop,ids,a.batch,True);group={x:{} for x in range(len(pop))}
  for r in rr:group[r['option']][r['seed']]=r
  assert all(len(x)==a.n for x in group.values())
  reward=lambda r:r['win']+.65*sum(r['ret'][1:])
  V=np.array([[reward(group[j][s]) for s in panel] for j in group]);w=V.mean(1);scores=[sum(r['win'] for r in v.values()) for v in group.values()]
  diff=(V[:a.dirs]-V[a.dirs:2*a.dirs]).mean(1);grad=diff@Y/a.dirs/sigma
  mom=.58*mom+.42*grad;var=.86*var+.14*grad**2
  mu=np.clip(mu+.225*(mom/(1-.58**(i+1)))/(np.sqrt(var/(1-.86**(i+1)))+.018)-.009*mu,-3.,3.)
  p=dict(p,option=mu.tolist(),option_training=dict(run=a.out,round=i+1,episodes=(i+1)*len(ss),unique=(i+1)*a.n));write(d/f'candidate{i+1:02}.json',p);write(d/f'games{i+1:02}.json',rr)
  stats=dict(scores=scores,n=a.n,total=len(rr),grad=grad.tolist(),mom=mom.tolist(),var=var.tolist(),sec=round(time.monotonic()-st,2));write(d/f'stats{i+1:02}.json',stats)
  print('FIT',i+1,'episodes',len(rr),'per-option wins',scores,'/',a.n,'sec',stats['sec'],flush=True)
if __name__=='__main__':main()
