"""A small, locally initialized attention policy over public entities and slot references."""
import base64, hashlib, math
from copy import deepcopy
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from jackdaw.engine.data import load
from player_observation import AREAS, tokens
from player_choice import families, joint_logits
from attention_spec import AttentionSpec, DEFAULT_SPEC

OPS='SelectBlind SkipBlind RerollBoss PlayHand Discard CashOut NextRound Reroll BuyCard BuyAndUse RedeemVoucher OpenBooster PickPackCard SkipPack SellCard UseConsumable SwapHandRight SwapJokersRight'.split()
CATS='zone source_zone set state deck blind_on_deck last_hand_played last_tarot_planet most_played_hand key mouth_hand type status tag orbital_hand edition seal rank suit target_rank target_suit to_do_poker_hand kind hand_type op'.split()
NUMS='rarity h_size stake money ante_num round_num hand_size joker_slots consumable_slots bankrupt_at discount_percent interest_amount interest_cap skips unused_discards hands_played probabilities_normal inflation rental_rate boss_rerolled win_ante deck_size discard_size hands_left discards_left discards_used reroll_cost free_rerolls chips disabled dollars score level mult played played_this_round eye_used slot count remaining hidden forced debuff perma_bonus eternal perishable rental pinned perish_tally cost sell_cost sellable x_mult loyalty_remaining caino_xmult invis_rounds steel_tally stone_tally driver_tally nine_tally yorick_discards remaining_uses choices_remaining total debuffed age'.split()
CI={k:i for i,k in enumerate(CATS)};NI={k:i for i,k in enumerate(NUMS)}

@lru_cache(1)
def vocab():
    vals=set(AREAS)|set(OPS)|set('board round current opened last_score blind handtype redeemed tag usage catalog event event_card'.split())
    for table in ('centers','blinds','tags','hands','seals'):vals.update(load(table))
    vals.update(c['set'] for c in load('centers').values() if isinstance(c.get('set'),str))
    for c in load('cards').values():vals.update((c['value'],c['suit']))
    vals.update('SELECTING_HAND BLIND_SELECT ROUND_EVAL SHOP PACK_OPENING GAME_OVER Small Big Boss SMALL BIG BOSS SELECT CURRENT UPCOMING DEFEATED SKIPPED foil holo polychrome negative Arcana Spectral Standard Buffoon Celestial'.split())
    return {s:i+2 for i,s in enumerate(sorted(vals))}  # 0=absent; 1=unknown public symbol

PRIOR_HEAD='public-prior/1'
BC_HEAD='behavior-clone/1'
SPLIT_HEAD='split-play-discard/1'
ORDERED_HEAD='ordered-targets/1'
LEGACY_HEAD='first-mean/1'
TARGET_SLOTS=5  # plays/discards: up to five; targeted consumables: source + up to three

@lru_cache(128)
def architecture(spec=DEFAULT_SPEC,head_kind=SPLIT_HEAD):
    # Keep the old fingerprint and flat parameter order for the original 1/4/32
    # model. Non-default head counts change semantics even when tensor sizes match.
    layout=(sorted(vocab()),CATS,NUMS,OPS,spec.width,'entity-attn/1')
    if spec!=DEFAULT_SPEC:layout+=('stack',spec.layers,spec.heads)
    if head_kind in (PRIOR_HEAD,BC_HEAD,SPLIT_HEAD,ORDERED_HEAD):layout+=('candidate-head',head_kind,TARGET_SLOTS)
    elif head_kind!=LEGACY_HEAD:raise ValueError('未知的候选动作头')
    if head_kind==BC_HEAD:
        from player_preview import DRAW_FEATURES, PLAY_KINDS
        layout+=('pre-ln-gelu-final-ln/1','held-mean-count/1',PLAY_KINDS,DRAW_FEATURES,
                 'proposal-gate/1','public-view-choice/1','no-hand-order')
    return hashlib.sha256(repr(layout).encode()).hexdigest()

def checkpoint_head(data,spec):
    if data is None:return SPLIT_HEAD
    for kind in (PRIOR_HEAD,BC_HEAD,SPLIT_HEAD,ORDERED_HEAD,LEGACY_HEAD):
        if data.get('architecture')==architecture(spec,kind):return kind
    raise ValueError('权重架构不匹配')

_VOLATILE_ZONES=frozenset(('board','round','last_score'))

def _fill_row(cat_row,num_row,zone,items,symbols):
    cat_row.fill(0);num_row.fill(0);cat_row[CI['zone']]=symbols[zone]
    for k,x in items:
        if isinstance(x,str):cat_row[CI[k]]=symbols.get(x,1)
        else:
            i=2*NI[k];num_row[i]=math.copysign(math.log1p(abs(x)),x);num_row[i+1]=1

@lru_cache(8192)
def _encoded_row(zone,items):
    # Parameters/embeddings are NOT cached. Only pure public input columns.
    cat=np.zeros(len(CI),dtype=np.int64);num=np.zeros(2*len(NI),dtype=np.float32)
    _fill_row(cat,num,zone,items,vocab())
    return cat,num

def encode(v,rows=None):
    if rows is None:rows=tokens(v)
    cat=np.empty((len(rows),len(CI)),dtype=np.int64);num=np.empty((len(rows),2*len(NI)),dtype=np.float32);refs={}
    symbols=vocab()
    for j,(zone,values) in enumerate(rows):
        if zone in AREAS:refs[zone,values['slot']]=j
        if zone in _VOLATILE_ZONES:
            _fill_row(cat[j],num[j],zone,values.items(),symbols)
        else:
            cat[j],num[j]=_encoded_row(zone,tuple(values.items()))
    return torch.from_numpy(cat),torch.from_numpy(num),refs

_OP_INDEX={op:i for i,op in enumerate(OPS)}

@torch.inference_mode(False)
def _action_layout(actions,starts):
    # A layout first seen during inference must still be usable in backward.
    # encode() emits each area's slot tokens contiguously. Zero is padding.
    base=dict(zip(AREAS,starts));ids=[];pointers=[]
    for a in actions:
        ids.append(_OP_INDEX[a.op]);ix=[base[z]+i for z,i in a.targets]
        if a.op.startswith('Swap'):ix.append(ix[0]+1)
        pointers.append(ix)
    width=max(1,max(map(len,pointers)))
    p=torch.tensor([row+[0]*(width-len(row)) for row in pointers],dtype=torch.long)
    n=(p!=0).sum(1,keepdim=True)
    return torch.tensor(ids,dtype=torch.long),p,n.clamp(min=1),n/5

_cached_layout=lru_cache(512)(_action_layout)

class PlayerAttention(nn.Module):
    def __init__(self,spec=DEFAULT_SPEC,head_kind=SPLIT_HEAD):
        super().__init__()
        self.spec=spec;self.head_kind=head_kind
        D=spec.width
        self.symbol=nn.Embedding(len(vocab())+2,D,padding_idx=0)
        self.field=nn.Parameter(torch.randn(len(CI),D)*.3)
        self.num=nn.Linear(len(NI)*2,D);self.norm=nn.LayerNorm(D)
        self.attn=nn.Sequential(*(nn.TransformerEncoderLayer(
            D,spec.heads,dim_feedforward=D*2,dropout=0,batch_first=True
        ) for _ in range(spec.layers)))
        self.ops=nn.Embedding(len(OPS),D)
        inputs=4 if head_kind==LEGACY_HEAD else 2+TARGET_SLOTS
        self.head=nn.Sequential(nn.Linear(D*inputs+1,D),nn.Tanh(),nn.Linear(D,1))
        # Neutral initial candidate scores (within each family for a split policy).
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

        if head_kind==SPLIT_HEAD:self._add_split_heads()

    def _add_split_heads(self):
        D=self.spec.width
        # head remains the play ranker. Other controls inherit their old scores
        # on upgrade, but discard should not inherit a teacher's play ranking.
        self.other_head=deepcopy(self.head)
        self.discard_head=nn.Sequential(nn.Linear(D*(2+TARGET_SLOTS)+1,D),nn.Tanh(),nn.Linear(D,1))
        self.family_gate=nn.Linear(D,3)
        self.order_head=nn.Sequential(nn.Linear(3*D+1,D),nn.Tanh(),nn.Linear(D,1))
        for layer in (self.discard_head[-1],self.family_gate,self.order_head[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def upgrade_ordered(self):
        if self.head_kind!=ORDERED_HEAD:raise ValueError('仅可升级有序共享动作头')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(67128);self._add_split_heads()
        self.head_kind=SPLIT_HEAD

    def board_context(self,view):
        return self._encoded_context(*encode(view))

    def _entity_inputs(self,cat,num):
        return self.norm((self.symbol(cat)*self.field).sum(1)+self.num(num))

    def _attend_entities(self,x):
        z=self.attn(x[None])[0]
        return torch.cat((z.new_zeros(1,self.spec.width),z)),z[:1]

    @staticmethod
    def _area_starts(refs):
        return tuple(1+refs.get((zone,0),-1) for zone in AREAS)

    def _encoded_context(self,cat,num,refs):
        table,z0=self._attend_entities(self._entity_inputs(cat,num))
        return table,z0,self._area_starts(refs)

    @staticmethod
    def action_layout(starts,actions):
        return _cached_layout(tuple(actions),starts) if len(actions)<=1024 else _action_layout(actions,starts)

    def _score_choices(self,ctx,actions,head,*,teacher=False):
        table,z0,starts=ctx
        return self._head(table,z0,*self.action_layout(starts,actions),head=head,op_weights=self.ops.weight.detach() if teacher else self.ops.weight)

    def decision_scores(self,ctx,actions,selecting):
        if self.head_kind!=SPLIT_HEAD:
            return self._score_choices(ctx,actions,self.head),None,None
        groups=families(actions)
        heads=(self.head,self.discard_head,self.other_head)
        if len(groups)==1:
            return self._score_choices(ctx,actions,heads[groups[0][0]]),None,groups
        scores=[];rows=[]
        for family,ix in groups:
            scores.append(self._score_choices(ctx,[actions[i] for i in ix],heads[family]));rows.extend(ix)
        raw=torch.empty(len(actions),device=ctx[0].device,dtype=ctx[0].dtype).index_copy(0,torch.tensor(rows,device=ctx[0].device),torch.cat(scores))
        return raw,self.family_gate(ctx[1])[0] if selecting else None,groups

    def forward(self,view,actions):
        raw,gate,groups=self.decision_scores(self.board_context(view),actions,view['state']=='SELECTING_HAND')
        return joint_logits(raw,gate,groups)

    def teacher_module(self):
        return self.head if self.head_kind==SPLIT_HEAD else self

    def teacher_logits(self,view,plays):
        if self.head_kind!=SPLIT_HEAD:return self(view,plays)
        with torch.no_grad():ctx=self.board_context(view)
        return self._score_choices(ctx,plays,self.head,teacher=True)

    def order_priority(self,ctx,move,n):
        # One priority per card, conditioned on this already chosen use/play
        # (including its item/selected cards), the whole table, and played vs held.
        table,z0,starts=ctx;base=dict(zip(AREAS,starts))
        hand=table[base['hand']:base['hand']+n]
        summary=table[[base[z]+i for z,i in move.targets]].mean(0)
        selected=hand.new_zeros((n,1));selected[[i for z,i in move.targets if z=='hand']]=1
        op=z0+self.ops.weight[_OP_INDEX[move.op]]
        return self.order_head(torch.cat((hand,summary.expand(n,-1),op.expand(n,-1),selected),1)).squeeze(-1)

    def _head(self,table,z0,ids,p,counts,size,head=None,op_weights=None):
        # Split the first affine layer by input block: algebraically identical to
        # concatenation, but project each public token once per position, not per candidate.
        head=self.head if head is None else head
        ops=self.ops.weight if op_weights is None else op_weights
        D=self.spec.width;lin=head[0];W=lin.weight
        if self.head_kind!=LEGACY_HEAD:
            K=p.size(1)
            if K>TARGET_SLOTS:raise ValueError('候选动作目标数超过有序输入槽位')
            T1=table.size(0)
            w_slots=W[:,2*D:(2+K)*D].view(D,K,D).transpose(0,1).reshape(K*D,D)
            slots=F.linear(table,w_slots).view(T1,K,D).transpose(0,1).reshape(K*T1,D)
            shifted=p+torch.arange(K,device=p.device,dtype=torch.long)*T1
            h=(F.linear(z0,W[:,:D],lin.bias)+F.embedding(ids,F.linear(ops,W[:,D:2*D]))
               +F.embedding(shifted,slots).sum(1)+size*W[:,-1])
            return head[2](head[1](h)).squeeze(-1)
        # Exact legacy layout for existing checkpoints only.
        first=F.linear(table,W[:,2*D:3*D]);rest=F.linear(table,W[:,3*D:4*D])
        h=(F.linear(z0,W[:,:D],lin.bias)+F.embedding(ids,F.linear(ops,W[:,D:2*D]))
           +F.embedding(p[:,0],first)+F.embedding(p,rest).sum(1)/counts+size*W[:,4*D])
        return head[2](head[1](h)).squeeze(-1)

def _model(spec,head_kind):
    if head_kind==BC_HEAD:
        from bc_policy import BehaviorClone
        return BehaviorClone(spec)
    if head_kind==PRIOR_HEAD:
        from prior_policy import PublicPrior
        return PublicPrior(spec)
    return PlayerAttention(spec,head_kind)

@lru_cache(128)
def parameter_count(spec=DEFAULT_SPEC,head_kind=SPLIT_HEAD):
    # Introspect the same PyTorch modules without allocating parameter storage.
    with torch.device('meta'):
        model=_model(spec,head_kind)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def fresh_model(spec=DEFAULT_SPEC,*,seed=67128,head_kind=SPLIT_HEAD):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed);return _model(spec,head_kind)

def dump(model):
    with torch.no_grad():
        buf=nn.utils.parameters_to_vector(model.parameters()).cpu().numpy().astype('<f4',copy=False)
    return {'architecture':architecture(model.spec,model.head_kind),'spec':model.spec.to_dict(),'f32':base64.b64encode(buf).decode('ascii')}

def restore(data,spec=None):
    if data is None:return fresh_model(spec if spec is not None else DEFAULT_SPEC)
    if not isinstance(data,dict):raise ValueError('无效的注意力权重')
    saved=AttentionSpec.parse(data.get('spec',DEFAULT_SPEC.to_dict()))
    if spec is not None and saved!=spec:raise ValueError('检查点和权重声明的模型结构不一致')
    kind=checkpoint_head(data,saved);expected=parameter_count(saved,kind)*4
    if not isinstance(data.get('f32'),str) or len(data['f32'])!=4*((expected+2)//3):raise ValueError('注意力权重结构或长度不匹配')
    raw=base64.b64decode(data['f32'],validate=True)
    if len(raw)!=expected:raise ValueError('注意力权重长度错误')
    a=np.frombuffer(raw,dtype='<f4');
    if not np.isfinite(a).all() or np.abs(a).max()>10000:raise ValueError('注意力参数超出范围')
    model=fresh_model(saved,head_kind=kind)
    nn.utils.vector_to_parameters(torch.from_numpy(a.copy()),model.parameters());return model
