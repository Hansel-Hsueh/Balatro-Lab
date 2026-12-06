"""60% progression on the explicitly separate, persistently played native copy.
Black imports an already pinned simulator result plus physical copy evidence; no original file is written.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse,time,json
import torch,numpy as np
import ladder_store as ls
from az_campaign import ROOT,read,write,sig,SHA,WEIGHTS,az,seeds,summ
from ladder_finetune import learnmodel,deploy,play,optimizer_data,update,pack
from copy_session import R,OUT,target,counter
LAB=R/'ladder'
def registry():
 m,copydir=target();LAB.mkdir(exist_ok=True);return ls.Store(copydir,LAB),m
def pinfile(d,name,obj):ls.put(d/name,ls.encode(obj))
def source_unchanged():
 return counter()==read(R/'session.json')['source']
def black_freeze():
 s,m=registry();f=s.stage(4)/'frozen';assert not f.exists() and source_unchanged()
 orig=ls.Store(Path(os.environ['APPDATA'])/'Balatro',ROOT/'.runtime/ladder_private');stage=orig.stage(4);h=m['candidate'];rr=orig.gate_count(4,h)
 assert rr>=s.minimum and ls.sha(ls.read(stage/'candidate'))==h
 evidence=read(OUT/'black-native-win.json');v=read(OUT/'black-terminal-visible.json')
 assert v['terminal']=='won' and v['ante']==9 and v['deck']=='b_plasma' and v['stake']==4 and v['chips']>=v['blind']>0 and evidence['formal_candidate']==h
 expected=m['source']['inventory']['plasma_wins'].copy();expected['4']+=1
 f_now,after=ls.capture(s.src);assert after==evidence['native_manifest'] and after['inventory']['plasma_wins']==expected
 f.mkdir(parents=True);ls.put(f/'model',ls.read(stage/'candidate'));ls.put(f/'original-protocol.json',ls.read(stage/'protocol.json'));ls.put(f/'evaluation.json',ls.read(stage/'gate-result.json'))
 pinfile(f,'copy-native.json',evidence);pinfile(f,'before.json',m['source']);pinfile(f,'after.json',after)
 native={k:sig(ROOT/k) for k in ['copy_play.py','copy_score.py','copy_hook.lua','native_visible.py','native_visible.lua','copy_session.py']}
 r=dict(stake=4,candidate_sha256=h,wins=rr,n=40,minimum=s.minimum,counts=[expected['4']-1,expected['4']],target='detached_native_slot1',
        native_controller_sha256=native,original_untouched=True,seeded=False,protocol_sha256=sig(f/'original-protocol.json'),native_record_sha256=sig(f/'copy-native.json'),parent=None)
 pinfile(f,'receipt.json',r);n=f/'next';n.mkdir();ls.put(n/'model',ls.read(f/'model'))
 pinfile(n,'parent.json',dict(parent_receipt_sha256=sig(f/'receipt.json'),stake=5,model_sha256=h))
 write(OUT/'black-frozen.json',r)
 # Export just the legitimate game-written data into a separate, immutable snapshot for the user.
 export=R/'exports'/'black-cleared';export.mkdir(parents=True);(export/'1').mkdir()
 for name,b in f_now.items():
  if b is not None:ls.put(export/name,b)
 assert ls.capture(export)[1]==after
 print('SEALED black',rr,'/40',r['counts'],'fork for BLUE',h[:16],flush=True)
def src_key():return {k:sig(ROOT/k) for k in ['ladder_finetune.py','ladder_checked.py','ladder_disable.py','ladder_e.py','ladder_ov.py','ladder_market.py','ladder_search.py','az_campaign.py','az_tape.py','az_look.py','ladder_policy.py']}
def make(s,n,a):
 f=s.stage(n-1)/'frozen';par=ls.read(f/'next/model');h=ls.sha(par);rr=read(f/'receipt.json');assert h==rr['candidate_sha256'] and ls.read(f/'model')==par and rr['counts'][1]>rr['counts'][0] and rr['wins']>=24
 start=json.loads(par)
 # Child is initialized from every learned weight (including the nonlinear head and low-rank update).
 return dict(algorithm='60-copy-L6',backbone=SHA,w=start['w'],delta=start['delta'],lowrank=start['lowrank'],market=start['market'],guard=24,look=3,level=1,stake=n,engine=sig(az.__file__),code=src_key(),parent_sha256=h,parent_receipt=sig(f/'receipt.json'))
def checked(s,n,p):
 assert p['stake']==n and p['code']==src_key() and p['engine']==sig(az.__file__) and p['parent_sha256']==sig(s.stage(n-1)/'frozen/model') and p['parent_receipt']==sig(s.stage(n-1)/'frozen/receipt.json')
def formal(s,n,p,m,c,out):
 st=s.stage(n);blob=ls.encode(p);h=ls.sha(blob)
 checked(s,n,p);assert source_unchanged()
 if st.exists():
  old=read(st/'protocol.json')['candidate_sha256'];assert h!=old;s.retire_failed(n,old)
 pt=s.start(n,blob);ss=pt['seeds'];known=set(read(ROOT/'runs/az_formal_01/panel.json')['seeds'])
 for base in (ROOT/'runs/ladder',OUT):
  for fp in base.glob('*/games*.json'):known.update(x['seed'] for x in read(fp))
 for fp in list(LAB.rglob('protocol.json'))+list((ROOT/'.runtime/ladder_private').rglob('protocol.json')):
  if fp!=st/'protocol.json':known.update(read(fp)['seeds'])
 assert len(ss)==len(set(ss))==40 and not known.intersection(ss)
 pinfile(st,'gate-start.json',dict(model=h,seeds=40,min=24,one_life=True))
 rows,_=play(m,c,p,ss,False,0,40)
 assert len(rows)==40 and {x['seed'] for x in rows}==set(ss)
 for r in rows:
  g=az.Game(r['seed'],'b_plasma',n,False)
  for ac in r['tape']:g.step(ac)
  assert g.is_terminal() and r['win']==ls.verdict(r['proof'])==int(g.run_won) and r['proof']['score']==g.chips and r['proof']['after_ante']==g.ante
 rep=dict(stake=n,back='b_plasma',candidate_sha256=h,games=[dict(r,stake=n,back='b_plasma',candidate_sha256=h,truncated=False,error=False) for r in rows])
 pinfile(st,'gate-result.json',rep);write(out/'gate.json',rep);write(out/'summary.json',summ(rows));print('FORMAL',n,s.gate_count(n,h),'/40',flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('verb',choices=['seal-black','train','dev','gate']);q.add_argument('--p');q.add_argument('--out');q.add_argument('--stake',type=int,default=5);q.add_argument('--tag',default='B5-L6-COPY-RL1');q.add_argument('--n',type=int,default=160);q.add_argument('--batch',type=int,default=64);q.add_argument('--lo',type=int,default=0);q.add_argument('--hi',type=int,default=6);q.add_argument('--lr',type=float,default=.00034)
 a=q.parse_args();s,branch=registry();n=a.stake;assert source_unchanged()
 if a.verb=='seal-black':return black_freeze()
 assert 5<=n<=8;d=OUT/a.out
 if a.verb=='train':
  if a.lo==0:
   p=make(s,n,a);d.mkdir(exist_ok=False);write(d/'init.json',p);write(d/'plan.json',dict(parent=p['parent_sha256'],tag=a.tag,n=a.n,lr=a.lr,stake=n,init='byte-identical parent before first gradient',checkpoints=[6,12,18],formal_rule='24/40 no retries'))
  else:p=read(d/f'candidate{a.lo:02}.json');plan=read(d/'plan.json');assert plan['tag']==a.tag and plan['n']==a.n and plan['lr']==a.lr
  checked(s,n,p);assert not (d/f'candidate{a.lo+1:02}.json').exists();m,c,par=learnmodel(p);opt=torch.optim.AdamW(par.values(),lr=a.lr,weight_decay=.004)
  if a.lo:opt.load_state_dict(torch.load(d/f'opt{a.lo:02}.pt',weights_only=True))
  for i in range(a.lo,a.hi):
   t=time.monotonic();gen,c=deploy(p);rr,tr=play(gen,c,p,seeds(a.tag,a.n,i*a.n),True,14801+333*n+i,a.batch);del gen
   stats=update(m,par,opt,optimizer_data(tr,rr),i+71*n,7000);p=dict(p,lowrank=pack(par),train=dict(stage=n,episodes=a.n*(i+1),round=i+1))
   write(d/f'candidate{i+1:02}.json',p);write(d/f'games{i+1:02}.json',rr);torch.save(opt.state_dict(),d/f'opt{i+1:02}.pt')
   sm=dict(**summ(rr),**stats,sec=time.monotonic()-t);write(d/f'summary{i+1:02}.json',sm);print('FIT',n,i+1,sm['wins'],'/',len(rr),'used',sm['used'],round(sm['sec'],1),flush=True)
  return
 p=read(a.p);checked(s,n,p);d.mkdir(exist_ok=False);write(d/'candidate.json',p);m,c=deploy(p)
 if a.verb=='gate':return formal(s,n,p,m,c,d)
 cohort=seeds(a.tag,a.n);write(d/'plan.json',dict(seeds=cohort,h=ls.sha(ls.encode(p))));rr,_=play(m,c,p,cohort,False,19,a.batch);write(d/'games01.json',rr);write(d/'summary.json',summ(rr));print('DEV',n,summ(rr),flush=True)
if __name__=='__main__':main()
