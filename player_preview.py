"""Candidate hints from the projected UI only. No Game object, trial plays, or future draws.

The level panel is not a score oracle. Unknown faces/hand-changing rules suppress the
hint; card editions, boss effects and joker triggers are NOT silently added to base chips.
"""
from collections import Counter
from functools import cached_property, lru_cache
from math import comb, isfinite, log
from typing import NamedTuple

import numpy as np

SUITS = ('Clubs','Diamonds','Hearts','Spades')
RANK = {str(i):i for i in range(2,11)} | dict(Jack=11, Queen=12, King=13, Ace=14)
DRAW_FEATURES = 1+3*len(SUITS)+2*len(RANK)
SUIT_BIT = {s:1<<i for i,s in enumerate(SUITS)}
RANKED_CARDS = {'c_base','m_bonus','m_mult','m_glass','m_steel','m_gold','m_lucky'}
PLAY_KINDS = ('','High Card','Pair','Two Pair','Three of a Kind','Straight','Flush',
              'Full House','Four of a Kind','Straight Flush','Five of a Kind','Flush House','Flush Five')
_KIND_INDEX = {kind:i for i,kind in enumerate(PLAY_KINDS)}
_MAX_MASK_HAND = 10
_SLOT_BITS = np.array([0]+[1<<i for i in range(_MAX_MASK_HAND)],dtype=np.intp)
_POPCOUNT = np.array([i.bit_count() for i in range(1<<_MAX_MASK_HAND)],dtype=np.int8)
_RANK_BITS = np.array([1<<i for i in range(13)]+[0],dtype=np.intp)  # -1 is unknown/padding
_STRAIGHT = np.zeros(1<<13,dtype=bool)
_STRAIGHT[[(31<<i) for i in range(9)]+[(1<<12)|15]]=True
_SUITS_INDEX = {s:i for i,s in enumerate(SUITS)}


class HandSelection(NamedTuple):
    slots: np.ndarray  # one-based hand indices, zero padding
    sizes: np.ndarray
    masks: np.ndarray | None
    membership: np.ndarray | None
    position: np.ndarray | None  # ordered slot/card indicator for the small-hand GEMM


def _selection_arrays(slots,n):
    sizes=np.count_nonzero(slots,axis=1)
    masks=membership=position=None
    if n<=_MAX_MASK_HAND:
        masks=np.bitwise_or.reduce(_SLOT_BITS[slots],axis=1)
        membership=((masks[:,None]&_SLOT_BITS[1:n+1])!=0).astype(np.float32)
        if 16<=len(slots)<=1024:
            position=np.zeros((len(slots),slots.shape[1]*n),dtype=np.float32)
            row,col=np.nonzero(slots)
            position[row,col*n+slots[row,col]-1]=1
    return HandSelection(slots,sizes,masks,membership,position)


def _selection(targets,n):
    width=max(1,max(map(len,targets),default=0))
    slots=np.array([[i+1 for _,i in row]+[0]*(width-len(row)) for row in targets],dtype=np.intp).reshape(len(targets),width)
    return _selection_arrays(slots,n)


@lru_cache(128)
def _binary_selection(data, width, n):
    # Own writable storage for torch.as_tensor; bytes are the compact cache key.
    slots=np.frombuffer(data,dtype='<u2').astype(np.intp).reshape(-1,width)
    return _selection_arrays(slots,n)


def selection_from_slots(slots,n):
    if n<=_MAX_MASK_HAND and len(slots)<=1024:
        return _binary_selection(slots.astype('<u2',copy=False).tobytes(),slots.shape[1],n)
    return _selection_arrays(slots.astype(np.intp,copy=False),n)


# Cache only public slot combinatorics, shared by plays and discards.
_cached_selection = lru_cache(128)(_selection)


def hand_selection(actions,n):
    targets=tuple(a.targets for a in actions)
    return (_cached_selection if n<=_MAX_MASK_HAND and len(targets)<=1024 else _selection)(targets,n)


def _positive(x):
    # These are the four inputs to the log panel, not arbitrary multipliers.
    try:return type(x) in (int,float) and x>0 and isfinite(x)
    except OverflowError:return False


class Hint(NamedTuple):
    kind: str
    level: float
    chips: float          # UI hand-level chips, before triggers
    mult: float           # UI hand-level mult, not a probability
    rank_chips: float     # additive scoring-card chips before retriggers / joker effects


@lru_cache(16384)
def _classify(faces):
    ranks=[r for r,_ in faces];counts=Counter(ranks);groups=sorted(counts.values(),reverse=True)
    flush=len(faces)==5 and len({s for _,s in faces})==1
    straight=len(counts)==5 and (max(ranks)-min(ranks)==4 or set(ranks)=={14,2,3,4,5})
    if groups[0]==5: kind='Flush Five' if flush else 'Five of a Kind'
    elif groups==[3,2]: kind='Flush House' if flush else 'Full House'
    elif flush and straight: kind='Straight Flush'
    elif groups[0]==4: kind='Four of a Kind'
    elif flush: kind='Flush'
    elif straight: kind='Straight'
    elif groups[0]==3: kind='Three of a Kind'
    elif groups[:2]==[2,2]: kind='Two Pair'
    elif groups[0]==2: kind='Pair'
    else: kind='High Card'
    if kind=='High Card':scoring=(ranks.index(max(ranks)),)
    elif kind in ('Pair','Two Pair','Three of a Kind','Four of a Kind'):
        scoring=tuple(i for i,r in enumerate(ranks) if counts[r]==groups[0])
    else:scoring=tuple(range(len(ranks)))
    return kind,scoring


@lru_cache(8192)
def _variant(faces,four,shortcut):
    """Public selection rules, including Four Fingers' union of straight/flush masks."""
    need=4 if four else 5
    ranks=[r for r,_ in faces];counts=Counter(r for r in ranks if r);stones={i for i,r in enumerate(ranks) if not r}
    groups=sorted(counts.values(),reverse=True);largest=max(groups,default=0)
    flushes={tuple(i for i,(_,mask) in enumerate(faces) if mask&bit) for bit in SUIT_BIT.values()}
    flushes={f for f in flushes if len(f)>=need}
    if len(flushes)>1:return None  # ambiguous wildcard subset; do not guess its scoring faces
    flush=set(next(iter(flushes),()));straight=set()
    # Ace participates at either end, not in a wrap-around K-A-2 straight.
    line=[(i,14 if i==1 else i) for i in range(1,15) if (14 if i==1 else i) in counts]
    run=[]
    for pos,r in line:
        if run and pos-run[-1][0]>(2 if shortcut else 1):
            if len(run)>=need:break
            run=[]
        run.append((pos,r))
    if len(run)>=need:
        rr={r for _,r in run};straight={i for i,r in enumerate(ranks) if r in rr}
    if largest==5:kind='Flush Five' if flush else 'Five of a Kind';used=set(range(len(faces)))
    elif groups==[3,2]:kind='Flush House' if flush else 'Full House';used=set(range(len(faces)))
    elif straight and flush:kind='Straight Flush';used=straight|flush
    elif largest==4:kind='Four of a Kind';used={i for i,r in enumerate(ranks) if counts[r]==4}
    elif flush:kind='Flush';used=flush
    elif straight:kind='Straight';used=straight
    elif largest>=2:
        kind='Three of a Kind' if largest==3 else 'Two Pair' if groups[:2]==[2,2] else 'Pair'
        used={i for i,r in enumerate(ranks) if counts[r]==largest}
    else:kind='High Card';used={ranks.index(max(ranks))}
    return kind,tuple(sorted(used|stones))


@lru_cache(8192)
def _reach_five(total,outs,draw,held):
    need=max(0,5-held)
    if need>min(outs,draw):return 0.
    return sum(comb(outs,i)*comb(total-outs,draw-i) for i in range(max(need,draw-(total-outs)),min(outs,draw)+1))/comb(total,draw)


@lru_cache(1024)
def _suit_draw_table(total,outs):
    # Indexed by draw size, held count (saturated at five), and suit.
    table=np.zeros((6,6,len(SUITS)))
    for n in range(min(total,5)+1):
        for held in range(6):
            table[n,held]=[_reach_five(total,o,n,held) for o in outs]
    return table


class PublicHints:
    def __init__(self,v):
        self._view=v
        hand=v['hand'];js=v['jokers'];self.levels=v['hands'];self.hand=hand
        self.faces=[(RANK[c['rank']],c['suit']) if not c.get('hidden') and c.get('rank') in RANK and c.get('suit') in SUITS and c.get('key') in RANKED_CARDS else None for c in hand]
        self.type_known=not any(j.get('hidden') for j in js)
        keys={j.get('key') for j in js if not j.get('debuff')};self.splash='j_splash' in keys
        self.four='j_four_fingers' in keys;self.shortcut='j_shortcut' in keys
        self.variant=bool(keys & {'j_four_fingers','j_shortcut','j_smeared'} or any(c.get('key') in ('m_wild','m_stone') for c in hand))
        self.special=[]
        if self.variant:
            for c,f in zip(hand,self.faces):
                if not c.get('hidden') and c.get('key')=='m_stone':self.special.append((0,0));continue
                if not c.get('hidden') and c.get('key')=='m_wild' and c.get('rank') in RANK and c.get('suit') in SUITS:f=RANK[c['rank']],c['suit']
                if f is None:self.special.append(None);continue
                r,s=f;mask=SUIT_BIT[s]
                if 'j_smeared' in keys:mask=9 if mask&9 else 6
                if c.get('key')=='m_wild' and not c.get('debuff'):mask=15
                self.special.append((r,mask))
        self.faces_known=all(self.faces)
        self.simple=(bool(hand) and self.faces_known and not js and not v['redeemed'] and v['blinds']['Boss']['status']!='CURRENT' and
                     v['deck']!='b_plasma' and all(c.get('key')=='c_base' and not any(c.get(k) for k in ('hidden','seal','edition','perma_bonus','debuff')) for c in hand))
        self.plasma=v['deck']=='b_plasma'
        self.nom=[]
        for c in hand:
            r=RANK.get(c.get('rank'),0);base=50 if c.get('key')=='m_stone' else 11 if r==14 else min(10,r)
            self.nom.append(0 if c.get('debuff') else base+c.get('perma_bonus',0)+30*(c.get('key')=='m_bonus')+50*(c.get('edition')=='foil'))
    @cached_property
    def _bins(self):
        bins=np.zeros((len(self.hand)+1,len(SUITS)+len(RANK)),dtype=np.int8)
        for i,f in enumerate(self.faces,1):
            if f is not None:
                bins[i,_SUITS_INDEX[f[1]]]=bins[i,len(SUITS)+f[0]-2]=1
        return bins

    @cached_property
    def _face_masks(self):
        return _SLOT_BITS[:len(self.hand)+1] @ self._bins

    def _counts(self,selection,*,kept=False):
        if selection.masks is not None:
            masks=selection.masks
            if kept:masks=masks^((1<<len(self.hand))-1)
            return _POPCOUNT[masks[:,None]&self._face_masks]
        # Expanded hands stay linear in the number of proposed subsets, not 2**H.
        count=self._bins[selection.slots].sum(axis=1)
        return self._bins.sum(axis=0)-count if kept else count

    @cached_property
    def _draw_data(self):
        v=self._view;catalog=v['catalog']
        if (not self.hand or not self.faces_known or not catalog or len(self.hand)!=v['board'].get('hand_size')
                or (v['current'].get('key')=='bl_serpent' and not v['current'].get('disabled'))):
            return None
        suits=[0]*len(SUITS);ranks=[0]*len(RANK)
        for c in catalog:
            s=_SUITS_INDEX.get(c.get('suit'));r=RANK.get(c.get('rank'));n=c.get('remaining')
            if s is None or r is None or c.get('key') not in RANKED_CARDS or type(n) is not int or n<0:
                return None
            suits[s]+=n;ranks[r-2]+=n
        total=sum(suits)
        if not total or total!=v['board'].get('deck_size'):return None
        return total,np.array(suits)/total,np.array(ranks)/total,_suit_draw_table(total,tuple(suits))

    @property
    def draw_known(self):return self._draw_data is not None

    @cached_property
    def _levels(self):
        out={}
        for kind in PLAY_KINDS[1:]:
            h=self.levels.get(kind)
            if h:
                values=tuple(h.get(key) for key in ('level','chips','mult'))
                if all(map(_positive,values)):out[kind]=values
        return out

    @cached_property
    def _level_values(self):
        return np.array([self._levels.get(k,(0.,0.,0.)) for k in PLAY_KINDS],dtype=np.float64)

    @cached_property
    def _level_panel(self):
        panel=np.zeros((len(PLAY_KINDS),5))
        panel[:,0]=known=self._level_values[:,0]>0
        np.log(self._level_values,out=panel[:,1:4],where=known[:,None])
        return panel

    @cached_property
    def _rank_slots(self):
        return np.array([-1]+[f[0]-2 if f else -1 for f in self.faces],dtype=np.intp)

    @cached_property
    def _nominal_slots(self):
        return np.array([0]+self.nom,dtype=np.float64)

    def play(self,indices):
        faces=tuple((self.special if self.variant else self.faces)[i] for i in indices)
        if not self.type_known or not 1<=len(faces)<=5 or not all(faces):return None
        result=_variant(faces,self.four,self.shortcut) if self.variant else _classify(faces)
        if result is None:return None
        kind,scoring=result;level=self._levels.get(kind)
        if level is None:return None
        used=range(len(indices)) if self.splash else scoring
        rank_chips=sum(self.nom[indices[j]] for j in used)
        if not _positive(level[1]+rank_chips):return None
        return Hint(kind,*level,rank_chips)

    def _plain_scores(self,selection):
        # Keep the scalar variant rules separate (wilds, stones, Four Fingers,
        # Shortcut, Smeared). Here every natural face has one suit and rank.
        counts=self._counts(selection)
        suits,ranks=counts[:,:4],counts[:,4:]
        largest=ranks.max(axis=1)
        pairs=(ranks==2).sum(axis=1)
        rs=self._rank_slots[selection.slots]
        five=selection.sizes==5
        straight=five&_STRAIGHT[np.bitwise_or.reduce(_RANK_BITS[rs],axis=1)]
        flush=five&(suits.max(axis=1)==5)
        k=_KIND_INDEX
        kinds=np.select(
            (largest==5,(largest==3)&(pairs==1),straight&flush,largest==4,
             flush,straight,largest==3,pairs==2,largest==2),
            (np.where(flush,k['Flush Five'],k['Five of a Kind']),np.where(flush,k['Flush House'],k['Full House']),
             k['Straight Flush'],k['Four of a Kind'],k['Flush'],k['Straight'],k['Three of a Kind'],k['Two Pair'],k['Pair']),
            default=k['High Card'])
        if self.splash:
            rank_chips=self._nominal_slots[selection.slots].sum(axis=1)
        else:
            repeated=(kinds==k['Pair'])|(kinds==k['Two Pair'])|(kinds==k['Three of a Kind'])|(kinds==k['Four of a Kind'])
            matches=np.take_along_axis(ranks,rs,axis=1)==largest[:,None]
            used=np.where(repeated[:,None],matches,True)&(selection.slots!=0)
            high=kinds==k['High Card']
            used[high]=False
            used[high,rs[high].argmax(axis=1)]=True
            rank_chips=np.where(used,self._nominal_slots[selection.slots],0.).sum(axis=1)
        valid=(selection.sizes>=1)&(selection.sizes<=5)
        if not self.faces_known:valid &= (rs>=0).sum(axis=1)==selection.sizes
        kinds[~valid]=0
        total=self._level_values[kinds,1]+rank_chips
        kinds[(self._level_values[kinds,0]==0)|(total<=0)|~np.isfinite(total)]=0
        return kinds,total

    def play_panel(self,selection):
        """Batched public kind IDs and five log-panel features, in candidate order."""
        n=len(selection.sizes)
        if not self.type_known:return np.zeros(n,dtype=np.intp),np.zeros((n,5))
        if self.variant or n<=1:
            kinds=np.zeros(n,dtype=np.intp);panel=np.zeros((n,5))
            for j,row in enumerate(selection.slots):
                h=self.play(tuple(int(i)-1 for i in row if i))
                if h is not None:
                    kinds[j]=_KIND_INDEX[h.kind]
                    panel[j]=(1,log(h.level),log(h.chips),log(h.mult),log(h.chips+h.rank_chips))
            return kinds,panel
        kinds,total=self._plain_scores(selection)
        panel=self._level_panel[kinds]
        np.log(total,out=panel[:,4],where=kinds!=0)
        return kinds,panel

    def discard_rows(self,selection):
        # Hypothetical equal-size draw without replacement; per-suit events
        # are neither disjoint nor a probability of clearing a blind.
        data=self._draw_data
        out=np.zeros((len(selection.sizes),DRAW_FEATURES))
        if data is None:return out
        total,suits,ranks,odds=data
        valid=(selection.sizes<=total)&(selection.sizes<=5)
        if not valid.any():return out
        held=self._counts(selection,kept=True)
        safe_draw=np.minimum(selection.sizes,min(total,5))
        # Retain the checkpoint's exact ordering: known flag, four suit
        # triples, then thirteen rank pairs.
        out[:,0]=1.
        out[:,1:13:3]=held[:,:4]/5
        out[:,2:13:3]=suits
        out[:,3:13:3]=odds[safe_draw[:,None],np.minimum(held[:,:4],5),np.arange(4)]
        out[:,13::2]=held[:,4:]/5
        out[:,14::2]=ranks
        out[~valid]=0.
        return out

    def discard(self,indices):
        selection=_selection((tuple(('hand',i) for i in indices),),len(self.hand))
        return tuple(self.discard_rows(selection)[0])


def next_plain_opportunity(view):
    """A post-discard TRAINING label, not a rollout of a proposed discard."""
    from player_actions import moves
    if view['state']!='SELECTING_HAND':return None
    hints=PublicHints(view)
    if not hints.simple:return None
    plays=[a for a in moves(view,allow_swap=False) if a.op=='PlayHand']
    if not plays:return None
    kinds,chips=hints._plain_scores(hand_selection(plays,len(hints.hand)))
    if not kinds.all():return None
    return float((chips*hints._level_values[kinds,2]).max())
