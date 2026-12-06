"""Optional cross-check: a vanilla sort while a pack displays a hand is expressed
as visible adjacent drags in Jackdaw when that engine disallows a direct SortHand.
Audit-only translation; never called by the trained policy. Unmatched runs are not hidden.
"""
import json
from pathlib import Path
from collections import Counter
from az_replay import jd_actions,ja,Game,a
D=Path(__file__).resolve().parent/'runs/az_formal_01'
def drags(g,j):
 d=g.canonical();pack=j.bot_view()['hand']['cards']
 def tuple_a(i):return (d.get(f'hand.{i}.card'),d.get(f'hand.{i}.key'),d.get(f'hand.{i}.edition'),d.get(f'hand.{i}.seal'))
 if any(d.get(f'hand.{i}.facing')!='front' for i in range(len(pack))):raise ValueError('not visibly sortable')
 # Use only visible rank and suit to sort. Equal front cards keep their order.
 desired=[tuple_a(i)[0] for i in range(len(pack))]
 now=[c['key'] for c in pack]
 if sorted(now)!=sorted(desired):raise ValueError('pack hand contents differ')
 for pos,t in enumerate(desired):
  k=now.index(t,pos)
  for i in range(k,pos,-1):
   j.step(ja.SwapHandLeft(i));now[i-1],now[i]=now[i],now[i-1]
def check(row):
 g=a.Game(row['seed'],'b_plasma',4,False);g.allow_skip=False;j=Game.new('b_plasma',4,row['seed'])
 dr=0
 for i,c in enumerate(row['tape']):
  try:
   old_target=j.blind.chips;old_a=j.ante;wasboss=j.blind.boss
   g.step(c)
   if c.startswith('sort ') and str(j.phase)=='pack_opening':
    drags(g,j);dr+=1
   else:
    for act in jd_actions(c):j.step(act)
   if (g.ante,g.round,g.dollars,g.chips)!=(j.ante,j.round,j.dollars,j.chips):raise ValueError('visible totals diverged')
   if str(j.phase)!={'round':'selecting_hand','pack':'pack_opening'}.get(g.phase,g.phase):raise ValueError('phase diverged')
   if g.phase=='round' and j.blind.chips!=g.blind_chips:raise ValueError('target differs')
  except Exception as e:return dict(match=False,step=i+1,seed=row['seed'],code=c,why=str(e),drags=dr)
 win=bool(wasboss and old_a==8 and str(j.phase)=='round_eval' and j.ante==9 and j.won and (j.chips>=old_target or row['proof']['bones'] and j.chips>=old_target*.25))
 return dict(match=win==bool(row['win']),win=win,seed=row['seed'],step=len(row['tape']),drags=dr)
def main():
 from concurrent.futures import ProcessPoolExecutor
 rows=sum([json.loads(p.read_text()) for p in sorted(D.glob('block*.json'))],[])
 with ProcessPoolExecutor(max_workers=5) as pool: rr=list(pool.map(check,rows,chunksize=10))
 n=len(rr);match=sum(int(x['match']) for x in rr);wins=sum(x.get('win',False) and x['match'] for x in rr);out=dict(n=n,matched=match,reference_wins_matching=wins,unmatched=n-match,scope='secondary fixed-tape replay with visible drags, no live policy rerun. Unmatched are not discarded from the formal panel.',unmatched_examples=[x for x in rr if not x['match']][:16],translated_sort_ops=sum(x['drags'] for x in rr))
 (D/'cross_replay.json').write_text(json.dumps(out,indent=2),encoding='utf8')
 print({k:v for k,v in out.items() if k!='unmatched_examples'})
if __name__=='__main__':main()
