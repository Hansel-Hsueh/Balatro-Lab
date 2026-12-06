"""Public-prior policy. A forecast (log1p chips) is not the utility of a play.

Only the forecast is fit to chip labels. The strategic residual, decision to play,
item use, discards and shop actions continue to learn from episode returns.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import log, log1p
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from player_attention import PlayerAttention, PRIOR_HEAD, TARGET_SLOTS, AREAS, encode, vocab
from player_choice import families, draw
from player_observation import tokens
from player_preview import PublicHints, DRAW_FEATURES, PLAY_KINDS, hand_selection

_HAND = AREAS.index('hand')
_HAND_MEMORY = frozenset(('board','round','blind','hand','jokers'))


@lru_cache(1)
def _play_symbols():
    return tuple(vocab().get(kind,1) if kind else 0 for kind in PLAY_KINDS)


@dataclass
class Context:
    table: torch.Tensor
    board: torch.Tensor
    starts: tuple
    view: dict
    zones: tuple
    inputs: torch.Tensor

    @cached_property
    def hints(self):return PublicHints(self.view)

    @cached_property
    def _play_rows(self):
        return [i for i,z in enumerate(self.zones,1) if z in _HAND_MEMORY or z=='handtype']

    @cached_property
    def _discard_rows(self):
        return [i for i,z in enumerate(self.zones,1) if z in _HAND_MEMORY or z=='catalog']

    # Cache row numbers only, not a tensor built in the caller's grad mode.
    @property
    def play_memory(self):return self.table[self._play_rows]

    @property
    def discard_memory(self):return self.table[self._discard_rows]

    @cached_property
    def resources(self):
        target=next((b['score'] for b in self.view['blinds'].values() if b['status']=='CURRENT'),0)
        r=self.view['round']
        return (log1p(max(0,target-r['chips'])),log1p(max(0,r.get('hands_left',0))),log1p(max(0,r.get('discards_left',0))))

    @property
    def hand(self):
        start=self.starts[_HAND]
        return self.table[start:start+len(self.view['hand'])]


class CandidateBatch(NamedTuple):
    hidden: torch.Tensor
    features: torch.Tensor | None = None
    estimate: torch.Tensor | None = None

    def row(self,i):
        # Reused only for no-grad order evidence and detached local targets.
        return CandidateBatch(*(x[i:i+1].detach() if x is not None else None for x in self))


class ScoredFamily(NamedTuple):
    indices: list[int]
    logits: torch.Tensor
    batch: CandidateBatch


def chosen_candidate(batches,j):
    for indices,_,batch in batches:
        if j in indices:return batch.row(indices.index(j))
    return None


class CandidateReader(nn.Module):
    """One contextual query per proposed action. Board entities are encoded just once."""
    def __init__(self,inputs,width,heads):
        super().__init__()
        self.query=nn.Linear(inputs,width)
        self.attn=nn.MultiheadAttention(width,heads,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.utility=nn.Linear(width,1)
        nn.init.zeros_(self.utility.weight);nn.init.zeros_(self.utility.bias)

    def forward(self,x,memory):
        return self.read_query(self.query(x),memory)

    def read_query(self,query,memory):
        q=query.tanh().unsqueeze(0);mem=memory.unsqueeze(0)
        z=self.attn(q,mem,mem,need_weights=False)[0]
        return self.norm((q+z)[0])


class LocalRead(nn.Module):
    """Supervised attention adapter. It can learn *where* to look from outcome
    labels without changing the public encoder or the policy's queries/keys.
    """
    def __init__(self,width,extra=0,initial=0.):
        super().__init__();k=max(4,width//4)
        self.q=nn.Linear(width,k,bias=False);self.k=nn.Linear(width,k,bias=False)
        self.read=nn.Linear(2*width+extra,k);self.out=nn.Linear(k,1)
        nn.init.zeros_(self.out.weight);nn.init.constant_(self.out.bias,initial)

    def forward(self,h,memory,extra=None):
        h=h.detach();m=memory.detach()
        attention=(self.q(h) @ self.k(m).T * self.k.out_features**-.5).softmax(1)
        parts=[h,attention @ m]
        if extra is not None:parts.append(extra)
        return self.out(self.read(torch.cat(parts,1)).tanh()).squeeze(1)


class ChipForecast(nn.Module):
    def __init__(self,width):
        super().__init__()
        # The sum of nominal scoring chips is known. Learn how the public hand
        # multiplier combines with it, in log units. Zero initially ignores mult.
        self.calibrate=nn.Linear(1,1,bias=False);nn.init.zeros_(self.calibrate.weight)
        self.effect=LocalRead(width)

    def forward(self,h,panel,ctx):
        hints=ctx.hints
        # panel columns: known, log level, log chips, log mult, log total nominal chips.
        mul=self.calibrate(panel[:,3:4]).squeeze(1);chips=panel[:,4]
        base=2*(torch.logaddexp(chips,mul)-log(2)) if hints.plasma else chips+mul
        base=torch.where(panel[:,0]>0,base,base.new_full((),log(20.)))
        if not hints.simple:base=base+self.effect(h,ctx.play_memory)
        return F.softplus(base)  # log1p of a nonnegative chip estimate


class PublicPrior(PlayerAttention):
    def __init__(self,spec):
        super().__init__(spec,PRIOR_HEAD)
        d=spec.width
        self.play=CandidateReader((TARGET_SLOTS+2)*d+5,d,spec.heads)
        self.discard=CandidateReader(3*d+DRAW_FEATURES,d,spec.heads)
        self.forecast=ChipForecast(d)
        # Immediate chips and long-term utility have different units. The policy
        # learns how much to weight each forecast in this board context.
        self.play_weight=nn.Linear(d,1);self.draw_weight=nn.Linear(d,1)
        nn.init.zeros_(self.play_weight.weight);nn.init.constant_(self.play_weight.bias,3.)
        nn.init.zeros_(self.draw_weight.weight);nn.init.ones_(self.draw_weight.bias)
        self.draw_forecast=LocalRead(d,DRAW_FEATURES,log1p(70))
        self.control_attn=nn.MultiheadAttention(d,spec.heads,batch_first=True)
        self.control_norm=nn.LayerNorm(d);self.item_utility=nn.Linear(d,1)
        nn.init.zeros_(self.item_utility.weight);nn.init.zeros_(self.item_utility.bias)
        self.family_gate=nn.Sequential(nn.Linear(5*d+5,d),nn.Tanh(),nn.Linear(d,4))
        self.value=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
        for module in (self.family_gate,self.value):
            nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
        self.order_head=nn.Sequential(nn.Linear(3*d+1,d),nn.Tanh(),nn.Linear(d,1))
        self.order_switch=nn.Linear(2*d+2,1)
        nn.init.zeros_(self.order_head[-1].weight);nn.init.zeros_(self.order_head[-1].bias)
        nn.init.zeros_(self.order_switch.weight);nn.init.constant_(self.order_switch.bias,-3.)

    def board_context(self,view):
        rows=tokens(view);cat,num,refs=encode(view,rows)
        inputs=self._entity_inputs(cat,num);table,board=self._attend_entities(inputs)
        return Context(table,board,self._area_starts(refs),view,tuple(z for z,_ in rows),inputs.detach())

    @torch.no_grad()
    def reordered_context(self,ctx,layout):
        # The hand's public slot numbers change, so attention must still run
        # on the full alternative board. Reuse unchanged pre-attention inputs.
        hand=[ctx.view['hand'][i] for i in layout];view=dict(ctx.view,hand=hand)
        rows=[('hand',{'slot':i,**card}) for i,card in enumerate(hand)]
        cat,num,_=encode(view,rows)
        inputs=ctx.inputs.clone();start=ctx.starts[_HAND]-1
        inputs[start:start+len(hand)]=self._entity_inputs(cat,num)
        table,board=self._attend_entities(inputs)
        return Context(table,board,ctx.starts,view,ctx.zones,inputs)

    def _play_features(self,ctx,actions):
        hand=ctx.hand;d=self.spec.width
        layout=hand_selection(actions,len(hand));slots=torch.as_tensor(layout.slots,device=hand.device)
        k=slots.size(1)
        kinds,panel=ctx.hints.play_panel(layout)
        panel=torch.as_tensor(panel,dtype=hand.dtype,device=hand.device)
        lin=self.play.query;w=lin.weight
        # Same affine layer as [board, slot_1, ..., slot_5, symbol, panel],
        # but project the board, hand slots and symbols before gathering.
        slot_w=w[:,d:(1+k)*d].reshape(d,k,d).transpose(0,1).reshape(k*d,d)
        slot_z=F.pad(F.linear(hand,slot_w),(0,0,1,0)).view(len(hand)+1,k,d)
        selected=slot_z[slots,torch.arange(k,device=hand.device)].sum(1)
        symbols=self.symbol(torch.tensor(_play_symbols(),device=hand.device))
        s=(TARGET_SLOTS+1)*d
        kind_z=F.linear(symbols,w[:,s:s+d])[torch.as_tensor(kinds,device=hand.device)]
        q=F.linear(ctx.board,w[:,:d],lin.bias)+selected+kind_z+F.linear(panel,w[:,-5:])
        return self.play.read_query(q,ctx.play_memory),panel

    def _play_batch(self,ctx,actions):
        h,panel=self._play_features(ctx,actions)
        with torch.no_grad():est=self.forecast(h,panel,ctx)
        return CandidateBatch(h,panel,est)

    def _play_utility(self,ctx,batch):
        # The actor may override the estimate, not train it to prefer an action.
        return self.play.utility(batch.hidden).squeeze(1)+self.play_weight(ctx.board)[0]*batch.estimate

    def play_outputs(self,ctx,actions):
        batch=self._play_batch(ctx,actions)
        return self._play_utility(ctx,batch),batch.estimate,batch.hidden

    def discard_features(self,ctx,actions):
        hand=ctx.hand;n,d=hand.shape
        layout=hand_selection(actions,n)
        count=torch.as_tensor(layout.sizes,device=hand.device).view(-1,1).clamp_min(1)
        odds=torch.as_tensor(ctx.hints.discard_rows(layout),dtype=hand.dtype,device=hand.device)
        lin=self.discard.query;w=lin.weight
        # Project both roles once per card. Linearity lets each subset sum
        # the selected projections and subtract them from the held-role total.
        role_w=w[:,d:3*d].reshape(d,2,d).transpose(0,1).reshape(2*d,d)
        projected=F.linear(hand,role_w)
        if layout.membership is not None:
            membership=torch.as_tensor(layout.membership,dtype=hand.dtype,device=hand.device)
            picked=membership @ projected
        else:
            slots=torch.as_tensor(layout.slots,device=hand.device)
            picked=F.embedding(slots,F.pad(projected,(0,0,1,0))).sum(1)
        chosen,removed=picked.chunk(2,dim=1)
        q=(F.linear(ctx.board,w[:,:d],lin.bias)+chosen/count
           +(projected[:,d:].sum(0)-removed)/(n-count).clamp_min(1)+F.linear(odds,w[:,3*d:]))
        return self.discard.read_query(q,ctx.discard_memory),odds

    def _control_features(self,ctx,actions):
        ids,p,_,size=self.action_layout(ctx.starts,actions)
        selected=F.pad(ctx.table[p],(0,0,0,TARGET_SLOTS-p.size(1))).flatten(1)
        x=torch.cat((ctx.board.expand(len(ids),-1),self.ops(ids),selected,size),1)
        q=self.head[1](self.head[0](x)).unsqueeze(0);all_tokens=ctx.table[1:].unsqueeze(0)
        return self.control_norm(q[0]+self.control_attn(q,all_tokens,all_tokens,need_weights=False)[0][0])

    def decision_scores(self,ctx,actions,selecting,*,batches=None):
        groups=families(actions,separate_items=True);scores=[];indices=[]
        compare=selecting and len(groups)>1;best=draw_best=ctx.board.new_zeros(1)
        proposals=[torch.zeros_like(ctx.board[0])]*4
        for family,ix in groups:
            a=[actions[i] for i in ix]
            if family==0:
                batch=self._play_batch(ctx,a);vals=self._play_utility(ctx,batch)
                best=batch.estimate.max().view(1)
            elif family==1:
                h,odds=self.discard_features(ctx,a)
                with torch.no_grad():est=self.draw_forecast(h,ctx.discard_memory,odds)
                batch=CandidateBatch(h,odds,est)
                vals=self.discard.utility(h).squeeze(1)+self.draw_weight(ctx.board)[0]*est
                draw_best=est.max().view(1)
            else:
                h=self._control_features(ctx,a);batch=CandidateBatch(h)
                vals=(self.item_utility if family==2 else self.head[-1])(h).squeeze(1)
            if batches is not None:batches.append(ScoredFamily(ix,vals,batch))
            if compare:
                # Compare one proposal per family, not the total mass of its many
                # subsets. Gate gradients don't teach a branch to game its summary.
                proposals[family]=vals.detach().softmax(0) @ batch.hidden.detach()
            indices.extend(ix);scores.append(vals)
        if len(groups)==1:return scores[0],None,groups
        flat=torch.cat(scores);raw=torch.empty_like(flat).index_copy(0,torch.tensor(indices,device=best.device),flat)
        gate=self.family_gate(torch.cat((ctx.board[0],*proposals,best,draw_best,best.new_tensor(ctx.resources)))) if compare else None
        return raw,gate,groups

    def teacher_module(self):return self.forecast.calibrate

    def mastery_outputs(self,view,plays):
        # Fixed exam uses the actual conditional play ranker, not a separate
        # classifier. During the course only the scalar calibration is trained.
        with torch.no_grad():
            ctx=self.board_context(view);h,panel=self._play_features(ctx,plays)
            preference=self.play.utility(h).squeeze(1)
        pred=self.forecast(h,panel,ctx)
        return preference+self.play_weight(ctx.board)[0].detach()*pred.detach(),pred

    @torch.no_grad()
    def order_candidate(self,ctx,move):
        return self._play_batch(ctx,[move]) if move.op=='PlayHand' else CandidateBatch(self._control_features(ctx,[move]))

    def decide_order(self,ctx,alternative,move,layout,training,rng,*,before=None,after=None):
        # Compare one proposed physical order to keeping the original. Both are
        # public input permutations, not game rollouts. Items have no chip label.
        with torch.no_grad():
            if before is None:before=self.order_candidate(ctx,move)
            if after is None:after=self.order_candidate(alternative,move)
            delta=after.estimate-before.estimate if move.op=='PlayHand' else ctx.board.new_zeros(1)
            moved=sum(i!=j for i,j in enumerate(layout))/len(layout)
            evidence=torch.cat((ctx.board[0],(after.hidden-before.hidden)[0],delta,delta.new_tensor([moved])))
        attempt=self.order_switch(evidence)
        choice,lp=draw(torch.cat((torch.zeros_like(attempt),attempt)),training,rng)
        return bool(choice),lp

    def order_priority(self,ctx,move,n):return super().order_priority((ctx.table,ctx.board,ctx.starts),move,n)
