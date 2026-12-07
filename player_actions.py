"""Propose controls from a projected player view, without consulting the live engine's mask."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb
from jackdaw.engine.data import load
from jackdaw.env.consumable_targets import get_consumable_target_spec

_TRACE_NAMES={'PlayHand':'play','Discard':'discard','SelectBlind':'select','SkipBlind':'skip','RerollBoss':'reroll_boss','NextRound':'next_round','CashOut':'cash_out','UseConsumable':'use','BuyCard':'buy','SellCard':'sell','Reroll':'reroll','PickPackCard':'pick','OpenBooster':'open','SkipPack':'skip_pack','RedeemVoucher':'redeem','BuyAndUse':'buy_use','SwapJokersRight':'move_joker','SwapHandRight':'move_hand'}

@dataclass(frozen=True,slots=True)
class Move:
    op:str
    targets:tuple=()    # (zone, zero-based public slot), never a card identity

    def engine(self):
        pos=[i for _,i in self.targets];op=self.op
        if op in ('PlayHand','Discard'):return [op,pos]
        if op=='SellCard':return [op,self.targets[0][0],pos[0]]
        if op in ('UseConsumable','PickPackCard','BuyAndUse'):return [op,pos[0],pos[1:] or None]
        return [op,*pos]

    def trace(self):
        if not self.targets:return _TRACE_NAMES[self.op],{}
        args={};cards=[]
        for z,i in self.targets:
            if z=='hand':cards.append(i)
            else:args[z]=i
        if cards:args['cards']=cards
        return _TRACE_NAMES[self.op],args

@lru_cache(1024)
def kind(key):return load('centers').get(key,{}).get('set')

@lru_cache(1024)
def spec(key):return get_consumable_target_spec(key)


def subsets(items,k):
    # Bound memory in exotic, greatly expanded hands, without consulting card faces.
    # Ordinary eight-card hands have only 218 selections across all sizes.
    n=len(items);count=comb(n,k)
    if count<=1024:yield from combinations(items,k);return
    for j in range(1024):
        rank=j*(count-1)//1023;ix=0;out=[]
        for left in range(k-1,-1,-1):
            while rank>=comb(n-ix-1,left):rank-=comb(n-ix-1,left);ix+=1
            out.append(items[ix]);ix+=1
        yield tuple(out)


def _card_moves(op,targets,choices,lo,hi,forced):
    if not forced.issubset(choices):return
    rest=[i for i in choices if i not in forced]
    for k in range(max(lo,len(forced)),min(len(choices),hi)+1):
        for ix in subsets(rest,k-len(forced)):
            indices=sorted((*ix,*forced)) if forced else ix
            yield Move(op,targets+tuple(('hand',i) for i in indices))

@lru_cache(64)
def _ordinary_moves(op,n,forced):
    # Only slot combinatorics, not board/card identities. Keep exceptional huge
    # hands out of the cache; never sample fewer candidates to speed training up.
    return tuple(_card_moves(op,(),range(n),1,5,forced))

@lru_cache(64)
def _swap_moves(op,zone,count):
    return tuple(Move(op,((zone,i),)) for i in range(count))

_SINGLETONS={op:Move(op) for op in ('SelectBlind','SkipBlind','RerollBoss','CashOut','NextRound','Reroll','SkipPack')}

def moves(v,allow_swap=True,*,legacy_hand_swap=False):
    out=[];state=v['state'];hand=v['hand'];n=len(hand);board=v['board'];money=v['money']-board.get('bankrupt_at',0)
    forced=frozenset(i for i,c in enumerate(hand) if c.get('forced'))
    def add(op,*targets):out.append(Move(op,targets) if targets else _SINGLETONS[op])
    def hand_moves(op):
        out.extend(_ordinary_moves(op,n,forced) if n<=10 else _card_moves(op,(),range(n),1,5,forced))
    def use(op,zone,i,c):
        if c['hidden']:return
        s=spec(c['key']);target=((zone,i),)
        if s.needs_card_targets:
            choices=[j for j,h in enumerate(hand) if s.target_filter!='no_edition' or not h.get('edition')]
            out.extend(_card_moves(op,target,choices,s.min_targets,s.max_targets,forced))
        elif s.target_filter!='all_hand' or n:add(op,*target)
    if state=='GAME_OVER':return out
    if state=='BLIND_SELECT':
        add('SelectBlind')
        if board.get('blind_on_deck') in ('Small','Big'):add('SkipBlind')
        if money>=10 and ('v_retcon' in v['redeemed'] or ('v_directors_cut' in v['redeemed'] and not board.get('boss_rerolled'))):add('RerollBoss')
    elif state=='SELECTING_HAND':
        hand_moves('PlayHand')
        if v['round']['discards_left']>0:hand_moves('Discard')
    elif state=='ROUND_EVAL':add('CashOut')
    elif state=='SHOP':
        add('NextRound')
        if money>=v['round']['reroll_cost']:add('Reroll')
        for zone,op in [('shop','BuyCard'),('packs','OpenBooster'),('vouchers','RedeemVoucher')]:
            for i,c in enumerate(v[zone]):
                if c['hidden'] or c.get('cost',float('inf'))>money:continue
                k=kind(c['key']);neg=c.get('edition')=='negative';cons=k in ('Tarot','Planet','Spectral')
                if zone=='shop' and cons:use('BuyAndUse',zone,i,c)
                if zone=='shop' and not neg and ((k=='Joker' and len(v['jokers'])>=board['joker_slots']) or (cons and len(v['consumables'])>=board['consumable_slots'])):continue
                add(op,(zone,i))
    elif state=='PACK_OPENING':
        add('SkipPack')
        for i,c in enumerate(v['pack']):use('PickPackCard','pack',i,c)
    else:raise ValueError('不支持的玩家决策阶段：'+state)
    for zone in ('jokers','consumables'):
        for i,c in enumerate(v[zone]):
            if c['hidden']:continue
            if c.get('sellable'):add('SellCard',(zone,i))
            if zone=='consumables':use('UseConsumable',zone,i,c)
    if allow_swap:
        if legacy_hand_swap and n>1:out.extend(_swap_moves('SwapHandRight','hand',n-1))
        nj=len(v['jokers'])
        if nj>1:out.extend(_swap_moves('SwapJokersRight','jokers',nj-1))
    return out


def behavior_choices(view):
    """Public controls recorded by full-game demonstrations, in execution order.

    A label identifies the executed Move.engine() action, not a teacher logit
    or an index in a different candidate list. Hand ordering is not implicit.
    """
    return moves(view, allow_swap=view['state']=='SHOP')
