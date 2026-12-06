"""Fit a rank-preserving temporal/cross-deck weight mixture from completed recovery generations.
All donors are pinned before selection. The shipped player is just a regular materialized neural
checkpoint (no additional native controller or training data at decision time)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys
from az_campaign import ROOT,read,write,seeds,sig
from ladder_store import encode,sha
from achievement_decks import inventory,stage_path,check_gate
from achievement_gate import certified
from blue_priority import pending
from blue_recovery import reference,evaluate
from copy_blue_select import paired
from blue_benchmark import behavior
from purple_league import actual
from ladder_finetune import unpack
CONFIGS=[
 ([.44,.36,.12,.08],[.46,.39,.12,.03]),
 ([.24,.31,.27,.18],[.40,.30,.22,.08]),
 ([.60,.15,.10,.15],[.34,.24,.12,.30]),
]
def finished(st):
 out=[]
 for d in st.glob('blue-recovery-*'):
  if not (d/'decision.json').exists():continue
  z=read(d/'decision.json');k=z.get('best')
  if not k:continue
  f=d/f'candidate{int(k):02}.json'
  if f.exists():out.append((int(d.name.split('-')[-1]),f))
 return sorted(out)
def next_generation(st):
 fs=finished(st)
 if len(fs)<2:return None
 j=fs[-1][0];f=st/f'blue-swa-fusion-{j:03}'
 if not (f/'decision.json').exists():return j
 if read(f/'decision.json')['qualified'] and not (f/'summary.json').exists():return j
 return None
def donor_file(st):
 # Only development outcomes, not official test wins, select the transferable checkpoint.
 entries=[]
 for deck in ['b_painted','b_anaglyph','b_nebula','b_erratic','b_black','b_abandoned']:
  if deck==st.parent.name:continue
  n=3 if deck=='b_black' else 5
  for _,f in finished(stage_path(deck,n)):
   d=read(f.parent/'decision.json');a=d['first'][str(d['best'])];b=d.get('confirm') or {}
   if b.get('n',0)<64:continue
   s=(a['wins']+b['wins']+.5)/(a['n']+b['n']+1)
   entries.append((s,str(f)))
 assert entries
 return Path(max(entries)[1])
def train(back,n,generation):
 progress=inventory();st=stage_path(back,n)
 if back not in pending(progress,5) or n!=max(progress[back])+1 or certified(back,n)[0]>=24:return
 from copy_average import mix
 d=st/f'blue-swa-fusion-{generation:03}';d.mkdir(exist_ok=True)
 pf=d/'plan.json';_,base=check_gate(back,n)
 if not pf.exists():
  paths=[f for gen,f in finished(st) if gen<=generation]
  assert len(paths)>=2 and paths[-1].parent.name==f'blue-recovery-{generation}'
  selected=[paths[-1],paths[-2],(paths[0].parent/'candidate06.json'),donor_file(st)]
  assert all(f.is_file() for f in selected)
  ref=reference(st)
  write(pf,dict(src=sig(__file__),mix=sig(ROOT/'copy_average.py'),donors=[(f.relative_to(ROOT).as_posix(),sig(f)) for f in selected],
                reference=ref.relative_to(ROOT).as_posix(),reference_hash=sig(ref),configs=CONFIGS,panels=[48,64,80]))
 plan=read(pf);assert plan['src']==sig(__file__) and plan['mix']==sig(ROOT/'copy_average.py')
 files=[ROOT/f for f,h in plan['donors']];assert all(sig(f)==h for f,(_,h) in zip(files,plan['donors']))
 ref=ROOT/plan['reference'];assert sig(ref)==plan['reference_hash']
 models=[read(f) for f in files];assert all(x['backbone']==base['backbone'] for x in models)
 import numpy as np
 prm=[{k:v.numpy() for k,v in unpack(x['lowrank']).items()} for x in models]
 issued={behavior(read(f.parent/'candidate.json')) for f in st.rglob('protocol.json') if f.parent!=d and (f.parent/'candidate.json').exists()}
 seedtag=f'BLUE-WEIGHT-TRANSFER-{back}-{n}-G{generation}'
 exclusion=d/'prior-seeds.json'
 if not exclusion.exists():
  known=set()
  for f in files:
   for nm in ('positions.json','prior-seeds.json'):
    if (f.parent/nm).exists():
     dd=read(f.parent/nm);known.update(dd['training_seeds'] if isinstance(dd,dict) else dd)
   for pat in ('games[0-9]*.json','held-*.json','baseline-*.json'):
    for ff in f.parent.glob(pat):known.update(r['seed'] for r in read(ff))
  for lab,num in zip(('FIT','A','B'),plan['panels']):
   ss=set(seeds(seedtag+lab,num));assert len(ss)==num and not ss&known;known.update(ss)
  write(exclusion,sorted(known))
 scores={}
 for k,(enc,hd) in enumerate(plan['configs'],1):
  cp=d/f'candidate{k:02}.json'
  if not cp.exists():
   x=dict(models[0],initial_attempt=sha(encode(base)),lowrank=mix(prm,enc,hd),fusion_plan=sig(pf))
   write(cp,x)
  x=read(cp);assert x['fusion_plan']==sig(pf) and x['lowrank'] not in [y['lowrank'] for y in models]
  if behavior(x) in issued:continue
  f=d/f'train-{k}.json'
  if not f.exists():write(f,evaluate(x,seeds(seedtag+'FIT',48)))
  rows=read(f);scores[k]=sum(r['win']+.003*r['proof']['before_ante'] for r in rows)
 if not scores:
  write(d/'decision.json',dict(qualified=False,best=0,first={},confirm=None));return
 k=max(scores,key=scores.get);winner=read(d/f'candidate{k:02}.json');panels={};changed=0
 for lab,num in zip(('A','B'),plan['panels'][1:]):
  ss=seeds(seedtag+lab,num);hf=d/f'held-{lab}-{k}.json';bf=d/f'baseline-{lab}.json'
  if not bf.exists():write(bf,actual(read(ref),ss))
  if not hf.exists():write(hf,evaluate(winner,ss))
  rr=read(hf);bb=read(bf);panels[lab]=paired(rr,bb)
  tapes={x['seed']:x['tape'] for x in bb};changed+=sum(tapes[x['seed']]!=x['tape'] for x in rr)
  write(d/'development.json',panels);print('Fusion',back,n,generation,lab,panels[lab],flush=True)
  if panels[lab]['improved']<=panels[lab]['lost']:break
 a=panels['A'];b=panels.get('B');good=bool(b and min(a['improved']-a['lost'],b['improved']-b['lost'])>0 and changed>=8)
 write(d/'decision.json',dict(qualified=good,best=k,first={str(k):a},confirm=b,changed=changed))
 if good and certified(back,n)[0]<24:
  from achievement_budget_gate import qualify
  qualify(back,n,d.name,evaluate)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
