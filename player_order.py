"""Hand order belongs to a committed action. All indices refer to its pre-action public hand."""
import numpy as np
import torch
from jackdaw.core import IllegalActionError
from player_actions import Move

# Guard exotic, very large hands without ever executing half a permutation.
MAX_SWAPS = 128
TARGETED = ('UseConsumable','BuyAndUse','PickPackCard')


def order_groups(view, move, *, verified_neutral=False):
    """Permute played and held cards separately; items may order their targets only."""
    if move.op!='PlayHand' and move.op not in TARGETED:return ()
    selected=tuple(i for zone,i in move.targets if zone=='hand')
    if move.op in TARGETED:return (selected,) if len(selected)>1 else ()
    # Ordinary unmodified cards with no jokers in a non-boss blind have no
    # left/right scoring effect. Do not spend physical swaps to permute ties.
    hand=view['hand']
    boss=view['blinds']['Boss']
    if (verified_neutral and not view['jokers'] and boss['status']=='CURRENT' and boss.get('key') in ('bl_club','bl_psychic') and
            all(c.get('key')=='c_base' and not any(c.get(k) for k in ('hidden','edition','seal','perma_bonus')) for c in hand)):
        return ()
    if (not view['jokers'] and view['blinds']['Boss']['status']!='CURRENT' and
        all(c.get('key')=='c_base' and not any(c.get(k) for k in ('hidden','edition','seal','debuff','perma_bonus')) for c in hand)):
        return ()
    kept=tuple(i for i in range(len(hand)) if i not in selected)
    return tuple(group for group in (selected,kept) if len(group)>1)


def _permutation_logp(priority, permutation):
    ranked=priority[list(permutation)]
    denom=ranked.flip([0]).logcumsumexp(0).flip([0])
    return (ranked[:-1]-denom[:-1]).sum()


def order_logp(priority, groups, layout):
    return sum(_permutation_logp(priority, [layout[i] for i in group] if layout else group)
               for group in groups)


def choose_order(priority, groups, training, rng, *, log_prob=True):
    """One bounded permutation choice per group (Plackett–Luce), never a swap loop."""
    scores=priority.detach().double().numpy()
    if not np.isfinite(scores).all():raise RuntimeError('非有限手牌顺序分数')
    layout=list(range(len(scores)));logp=None
    for group in groups:
        values=scores[list(group)]
        if training:values=values+rng.gumbel(size=len(group))
        permutation=[group[j] for j in np.argsort(-values,kind='stable')]
        for dest,source in zip(group,permutation):layout[dest]=source
        if training and log_prob:
            term=_permutation_logp(priority,permutation)
            logp=term if logp is None else logp+term
    return (() if all(i==v for i,v in enumerate(layout)) else tuple(layout)),logp


def submit_ordered(game, move, layout):
    """Apply physical swaps, then the real action at its original set of slots.

    No trial plays or simulated score queries. A refused order falls back to the
    original arrangement; a refused primary action is reported to the policy.
    The return value refers to ORIGINAL slots for the replay and public memory.
    """
    if not layout:
        game.step(move.engine());return move,{}
    if move.op!='PlayHand' and move.op not in TARGETED:raise ValueError('此操作没有手牌顺序')
    slots=list(range(len(layout)))
    if sorted(layout)!=slots:raise ValueError('无效的手牌排列')
    targets={i for z,i in move.targets if z=='hand'}
    if {layout[i] for i in targets}!=targets:raise ValueError('排列改变了选中的牌')
    if move.op in TARGETED and any(i not in targets and v!=i for i,v in enumerate(layout)):
        raise ValueError('道具不能顺带重排未选牌')
    swaps=[]
    for dest,source in enumerate(layout):
        j=slots.index(source,dest)
        if len(swaps)+j-dest>MAX_SWAPS:
            game.step(move.engine());return move,dict(order_fallback='limit')
        while j>dest:
            swaps.append(j-1);slots[j-1],slots[j]=slots[j],slots[j-1];j-=1
    applied=0
    try:
        for j in swaps:
            game.step(['SwapHandRight',j]);applied+=1
        game.step(move.engine())
    except IllegalActionError:
        try:
            for j in reversed(swaps[:applied]):game.step(['SwapHandRight',j])
        except IllegalActionError as exc:
            raise RuntimeError('无法恢复被拒绝的手牌顺序，中止本局') from exc
        game.step(move.engine())
        return move,dict(order_fallback='rejected',order_swaps=2*applied)
    actual=Move(move.op,tuple((z,layout[i] if z=='hand' else i) for z,i in move.targets))
    return actual,dict(hand_order=list(layout),order_swaps=applied)
