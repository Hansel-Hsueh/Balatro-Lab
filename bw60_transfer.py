"""Frozen public AnteZero policy as a Jackdaw demonstration teacher. No engine handles."""
from functools import lru_cache
from az_campaign import SHA, WEIGHTS, sig, load_model, Actor, K
from achievement_native import DeckPlayer
from black_white_teacher_v2 import sorted_line
from black_white_teacher_g60_bank import decide as rules
from player_actions import kind
import numpy as np
import torch

@lru_cache(1)
def teacher():
    assert sig(WEIGHTS)==SHA,'release checkpoint mismatch'
    torch.set_num_threads(1);model,_,_=load_model(WEIGHTS)
    p=DeckPlayer.__new__(DeckPlayer);p.actor=Actor(np.zeros(K),model,False,np.random.default_rng(0));p.allow_skip=False;p.tag_weights=None;p.tactics=None;p.search_stamp=None;p.back='b_black';p.stake=1
    return p

def code(a):
    op=a.op
    simple={'CashOut':'cash_out','SelectBlind':'select','NextRound':'end_shop','Reroll':'reroll','SkipPack':'skip_pack'}
    if op in simple:return simple[op]
    if op not in ('PlayHand','Discard','BuyCard','BuyAndUse','OpenBooster','PickPackCard','UseConsumable','SellCard','RedeemVoucher'):return None
    mask=sum(1<<i for z,i in a.targets if z=='hand');z,i=a.targets[0]
    if op in ('PlayHand','Discard'):return f"{'play' if op=='PlayHand' else 'discard'} {mask}"
    word={'BuyCard':'buy','BuyAndUse':'buy_use','RedeemVoucher':'redeem','OpenBooster':'open','PickPackCard':'pick','UseConsumable':'use','SellCard':'sell_joker' if z=='jokers' else 'sell_consumable'}[op];return f'{word} {i}'+(f' {mask}' if op in ('UseConsumable','BuyAndUse','PickPackCard') else '')

def adapt(v,legal):
    b=v['board'];r=v['round'];cur=v['current'];phase=v['state'];blinds=[dict(c,status=c['status'].title(),target=c['score'],on_deck=(b['blind_on_deck']==k),reward=3+i) for i,(k,c) in enumerate(v['blinds'].items())];cb=next((c for c in blinds if c['status']=='Current'),next((c for c in blinds if c['on_deck']),blinds[-1]));current=cur.get('key') or cb['key'];owned=[]
    for c in v['jokers']:
        j=dict(c)
        for src,dst in [('chips','bonus'),('target_rank','rank'),('target_suit','suit')]:
            if src in c:j[dst]=c[src]
        owned.append(j)
    if phase=='PACK_OPENING':phase='TAROT_PACK'
    catalog=[dict(c,n=c['count'],unplayed=c.get('remaining',0)) for c in v['catalog']]
    w=dict(schema=1,deck=v['deck'],stake=v['stake'],state=phase,ante=v['ante_num'],round=v['round_num'],blinds=blinds,hand=v['hand'],consumables=v['consumables'],shop=v['shop'],vouchers=v['vouchers'],boosters=v['packs'],pack=v['pack'],tags=v['tags'],jokers=owned,legal=legal,hand_limit=b['hand_size'],joker_limit=b['joker_slots'],cons_limit=b['consumable_slots'],money=v['money'],blind=cb['target'],chips=r['chips'],levels=v['hands'],used=v['redeemed'],skips=b['skips'],current=current,boss=cb is blinds[-1],disabled=cur.get('disabled',False),hands=r['hands_left'],discards=r['discards_left'],hands_played=r['hands_played'],discards_used=r['discards_used'],draw_n=b['deck_size'],total_n=sum(c['n'] for c in catalog),choices=v['opened'].get('choices_remaining',0),reroll_cost=r['reroll_cost'],free_rerolls=r['free_rerolls'],base_hands=3+sum(k in v['redeemed'] for k in ('v_grabber','v_nacho_tong')),base_discards=3+sum(k in v['redeemed'] for k in ('v_wasteful','v_recyclomancy')),pchance=b['probabilities_normal'],bank=b['bankrupt_at'],interest_cap=b['interest_cap'],interest_amount=b['interest_amount'],last_poker_hand=b.get('last_hand_played'),last_tarot_planet=b.get('last_tarot_planet'),discount_percent=b['discount_percent'],played_hands={k:h['played_this_round'] for k,h in v['hands'].items()},tarot_usage=sum(n for k,n in v['usage'].items() if kind(k)=='Tarot'),planet_usage=sum(n for k,n in v['usage'].items() if kind(k)=='Planet'))
    if all('remaining' in c for c in v['catalog']):w['deck_catalog']=catalog
    return w

def decide(v,choices,mode):
    if len(choices)==1:return choices[0]
    if mode=='market' and v['state']=='SELECTING_HAND':return rules(v,choices)
    if v['state']=='SHOP':
        line=v['jokers'];pos={id(c):i for i,c in enumerate(sorted_line(line))}
        for a in choices:
            if a.op=='SwapJokersRight':
                i=a.targets[0][1]
                if pos[id(line[i])]>pos[id(line[i+1])]:return a
    lookup={k:a for a in choices if (k:=code(a)) is not None}
    if len(lookup)==1:return next(iter(lookup.values()))
    if not lookup:return rules(v,choices)
    if any(c.get('hidden') for c in v['jokers']):return rules(v,choices)
    w=adapt(v,list(lookup))
    try:a,_=teacher().act(w)
    except ValueError as e:
        # An actually refused card selection can leave a non-rectangular action set.
        # Use the public heuristic on the remaining options, not a hidden legality query.
        if str(e) not in ('exact action space exceeds MAX_OPS','public layout exceeds token limit','no supported public action'):raise
        return rules(v,choices)
    return lookup[a]
