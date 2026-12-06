"""Audit all test tapes using a single-game API without the network, then run a
secondary cross-implementation check on the first 128 assigned seeds (not selected wins)."""
from pathlib import Path
from collections import Counter
import json,math
import antezero_sim as a
from jackdaw.core import Game
from jackdaw.engine import actions as ja
from az_final import D,inputs,BLOCK,N,read,write

def ind(x):return tuple(i for i in range(x.bit_length()) if x>>i&1)
def jd_actions(c):
 s=c.split();k=s[0];nums=list(map(int,s[1:]))
 if k in ('select','skip','reroll_boss','reroll','end_shop','cash_out','skip_pack'):
    yield {'select':ja.SelectBlind,'skip':ja.SkipBlind,'reroll_boss':ja.RerollBoss,'reroll':ja.Reroll,'end_shop':ja.NextRound,'cash_out':ja.CashOut,'skip_pack':ja.SkipPack}[k]();return
 i=nums[0]
 if k=='play':yield ja.PlayHand(ind(i))
 elif k=='discard':yield ja.Discard(ind(i))
 elif k=='buy':yield ja.BuyCard(i)
 elif k=='buy_use':yield ja.BuyAndUse(i,ind(nums[1]) or None)
 elif k=='pick':yield ja.PickPackCard(i,ind(nums[1]) or None)
 elif k=='use':yield ja.UseConsumable(i,ind(nums[1]) or None)
 elif k=='open':yield ja.OpenBooster(i)
 elif k=='redeem':yield ja.RedeemVoucher(i)
 elif k in ('sell_joker','sell_consumable'):yield ja.SellCard('jokers' if k=='sell_joker' else 'consumables',i)
 elif k=='sort':yield ja.SortHand('rank' if i==0 else 'suit')
 elif k in ('move_hand','move_joker'):
    end=nums[1];direc=1 if end>i else -1
    ctor=(ja.SwapHandRight if direc>0 else ja.SwapHandLeft) if k=='move_hand' else (ja.SwapJokersRight if direc>0 else ja.SwapJokersLeft)
    for j in range(i,end,direc):yield ctor(j)
 else:raise ValueError(c)
def run():
 f,p=inputs();assert (D/'summary.json').exists()
 rr={r['seed']:r for j in range(N//BLOCK) for r in read(D/f'block{j:02}.json')}
 err=[];diag=[];wins=0;partial=0;complete=0;wj=0; steps=0;crossn=128
 for i,s in enumerate(p['seeds']):
  row=rr[s];g=a.Game(s,'b_plasma',4,False);g.allow_skip=False;j=Game.new('b_plasma',4,s) if i<crossn else None
  for step,c in enumerate(row['tape']):
   prev_ante=g.ante; prev_target=g.blind_chips; prev_phase=g.phase; prev_clear=g.blinds_cleared
   g.step(c)
   if j is not None:
    try:
     for act in jd_actions(c):j.step(act)
     ph={'round':'selecting_hand','pack':'pack_opening'}.get(g.phase,g.phase)
     expected=(ph,g.ante,g.round,g.dollars,g.chips)
     actual=(str(j.phase),j.ante,j.round,j.dollars,j.chips)
     if expected!=actual:raise ValueError(f'{expected} != {actual}')
     if g.phase=='round' and j.blind.chips!=g.blind_chips:raise ValueError('blind target differs')
     partial+=1
    except Exception as e:
     diag.append(dict(seed=s,step=step+1,act=c,reason=str(e)))
     j=None
  t=row['proof'];d=g.canonical()
  strict=bool(g.phase=='round_eval' and prev_phase=='round' and prev_ante==8 and g.ante==9 and d.get('blind_states.Boss')=='Defeated' and prev_clear+1==g.blinds_cleared and (g.chips>=prev_target or t['bones'] and g.chips>=prev_target*.25))
  if not (g.is_terminal() and strict==g.run_won==bool(row['win']) and g.chips==t['score'] and prev_target==t['target'] and prev_ante==t['before_ante']):err.append((s,prev_phase,g.phase,prev_target,g.chips))
  else:wins+=int(strict)
  if j is not None:
   complete+=1;wj+=int(j.phase=='round_eval' and j.ante==9)
  steps+=len(row['tape'])
 report={'single_game_replays':N,'matching_wins':wins,'steps':steps,'mismatches':err,
         'secondary':{'engine':'Jackdaw 1.2.0 vanilla Game.step (no native game opened)','seeds_assigned':crossn,'entire_tape_matched':complete,'wins_among_matching':wj,'matching_steps':partial,'first_mismatches':diag}}
 write(D/'replay_audit.json',report)
 print('strict replay',N,'wins',wins,'errors',len(err),'steps',steps,'secondary fully matched',complete,'/',crossn,'matching steps',partial)
 if err:print('first errors',err[:4]);raise SystemExit(1)
if __name__=='__main__':run()
