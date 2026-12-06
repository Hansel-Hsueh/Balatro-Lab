"""Workbench observation contract. Project *only* jackdaw.player_view/1, never a snapshot/bot_view.

The resulting rows contain only scalars. No opaque card handles, arbitrary ability
blobs, seed, draw order, or roll/score previews cross this boundary.
"""
from collections import Counter
from functools import lru_cache
import math
from jackdaw.engine.data import load

SCHEMA = 'balatro-player-view/1'
AREAS = ('hand','jokers','consumables','shop','vouchers','packs','pack')

@lru_cache(256)
def _names(s):return tuple(s.split())

def fields(d, names):
    if type(d) is not dict and not isinstance(d,dict):return {}
    out={}
    for k in (_names(names) if type(names) is str else names):
        x=d.get(k)
        if x is not None:
            t=type(x)
            if t is int or t is str or t is bool or (t is float and math.isfinite(x)):out[k]=x
    return out

# These are UI tooltip counters, not ratings of how good an item is. No generic
# ability.extra or arbitrary round targets (e.g. an unowned Idol's target).
COUNTERS = {}
for names,attrs in [
    ('green_joker red_card ride_the_bus trousers flash popcorn swashbuckler ceremonial', 'mult'),
    ('ramen constellation madness vampire hologram lucky_cat glass campfire obelisk hit_the_road', 'x_mult'),
    ('loyalty_card','loyalty_remaining'), ('caino','caino_xmult'), ('invisible','invis_rounds'),
    ('steel_joker','steel_tally'), ('stone','stone_tally'), ('drivers_license','driver_tally'),
    ('cloud_9','nine_tally'), ('todo_list','to_do_poker_hand'), ('yorick','x_mult yorick_discards'),
]:
    COUNTERS.update({'j_'+key:_names(attrs) for key in names.split()})
CHIP_COUNTERS = {'j_'+k for k in ('wee','square','runner','castle','ice_cream')}
TARGETS={'j_idol':('idol_card',_names('rank suit')),'j_mail':('mail_card',_names('rank')),
         'j_ancient':('ancient_card',_names('suit')),'j_castle':('castle_card',_names('suit'))}
_F_HIDDEN=_names('forced')
_F_CARD=_names('key forced debuff edition seal')
_F_CENTER=_names('set rarity')
_F_RS=_names('rank suit')
_F_PERMA=_names('perma_bonus')
_F_STICKERS=_names('eternal perishable rental pinned perish_tally')
_F_COST=_names('cost')
_F_SELLABLE=_names('sellable')
_F_SELL_COST=_names('sell_cost')
_F_CHIPS=_names('chips')
_F_DOLLARS=_names('dollars')
_F_HSIZE=_names('h_size')
_F_BLIND=_names('key tag')
_F_ORBITAL=_names('orbital_hand')
_F_ACTIVE=_names('key disabled dollars mouth_hand')
_F_HANDTYPE=_names('level chips mult played played_this_round')
_F_ROUND=_names('hands_left hands_played discards_left discards_used reroll_cost free_rerolls')
_F_BOARD=_names('hand_size joker_slots consumable_slots bankrupt_at discount_percent interest_amount interest_cap skips unused_discards hands_played last_hand_played last_tarot_planet most_played_hand blind_on_deck boss_rerolled probabilities_normal inflation rental_rate')
_F_WIN_ANTE=_names('win_ante')
_F_PILES=_names('deck_size discard_size')
_F_OPENED=_names('kind choices_remaining')
_F_LAST_SCORE=_names('hand_type chips mult total dollars debuffed')
_F_BOARD_TOP=_names('state deck stake money ante_num round_num')

def card(c, zone, rnd, centers=None):
    # Hidden even if an upstream adapter accidentally includes its other fields.
    if c.get('face_down') is not False:
        return {'hidden':True, **fields(c,_F_HIDDEN)}
    row={'hidden':False, **fields(c,_F_CARD)}
    key=c.get('key','');ability=c.get('ability') or {}
    center=(centers if centers is not None else load('centers')).get(key,{})
    row.update(fields(center,_F_CENTER))
    if key!='m_stone':row.update(fields(c,_F_RS))
    if key.startswith('m_') or key=='c_base':row.update(fields(ability,_F_PERMA))
    stickers=c.get('stickers')
    if stickers:row.update(fields(stickers,_F_STICKERS))
    if zone in ('shop','vouchers','packs'):row.update(fields(c,_F_COST))
    if zone in ('jokers','consumables'):
        row.update(fields(c,_F_SELLABLE))
        if c.get('sellable'):row.update(fields(c,_F_SELL_COST))
    if not row.get('debuff'):
        cnt=COUNTERS.get(key)
        if cnt:row.update(fields(ability,cnt))
        if key in CHIP_COUNTERS:row.update(fields(ability.get('extra'),_F_CHIPS))
        elif key=='j_rocket':row.update(fields(ability.get('extra'),_F_DOLLARS))
        elif key=='j_turtle_bean':row.update(fields(ability.get('extra'),_F_HSIZE))
        elif key=='j_selzer' and type(ability.get('extra')) in (int,float):row['remaining_uses']=ability['extra']
        if key in TARGETS:
            target,attrs=TARGETS[key]
            row.update({'target_'+k:v for k,v in fields(rnd.get(target),attrs).items()})
    return row

@lru_cache(1024)
def _catalog_key(center,edition,seal,bonus,rank,suit):
    vals=(('edition',edition),('key',center),('perma_bonus',bonus),('rank',rank),('seal',seal),('suit',suit))
    tup=tuple((k,x) for k,x in vals if type(x) in (bool,str) or type(x) in (int,float) and math.isfinite(x))
    return tup,dict(tup)

def deck_catalog(deck, uncertain):
    # Native View Deck groups cards, it doesn't show pile slots. Hide the
    # remaining/greyed split conservatively when a dealt card is concealed.
    acc={}
    for c in deck:
        center=c.get('key');stone=center=='m_stone'
        attrs=(center,c.get('edition'),c.get('seal'),c.get('perma_bonus'),None if stone else c.get('rank'),None if stone else c.get('suit'))
        try:key,base=_catalog_key(*attrs)
        except TypeError:key,base=_catalog_key.__wrapped__(*attrs)  # ignore a non-scalar field without hashing it
        entry=acc.get(key)
        if entry is None:acc[key]=[base,1,1 if c.get('remaining') else 0]
        else:
            entry[1]+=1
            if c.get('remaining'):entry[2]+=1
    if uncertain:return [{**acc[k][0],'count':acc[k][1]} for k in sorted(acc)]
    return [{**acc[k][0],'count':acc[k][1],'remaining':acc[k][2]} for k in sorted(acc)]

def project(p):
    if p.get('format')!='jackdaw.player_view/1':raise ValueError('需要 Jackdaw 玩家视图，不接受内部快照')
    run,g,r=p['run'],p['game'],p['current_round'];phase=p['phase'].upper();centers=load('centers')
    shop=(p.get('shop') or {}) if phase=='SHOP' else {};pack=(p.get('pack') or {}) if phase=='PACK_OPENING' else {}
    zones=(p['hand'] if phase in ('SELECTING_HAND','PACK_OPENING') else [],p['jokers'],p['consumables'],
           shop.get('jokers',[]),shop.get('vouchers',[]),shop.get('boosters',[]),pack.get('cards',[]))
    area={k:[card(c,k,r,centers) for c in seq] for k,seq in zip(AREAS,zones)}
    blinds={}
    for k in ('Small','Big','Boss'):
        b=p['blinds'][k];row=fields(b,_F_BLIND)
        if b.get('tag')=='tag_orbital':row.update(fields(b,_F_ORBITAL))
        blinds[k]=dict(type=k.upper(),status=b['state'].upper(),score=b['chips'],**row)
    active=p.get('blind') or {};current=fields(active,_F_ACTIVE)
    if phase=='SELECTING_HAND' and active.get('chips') is not None:
        for b in blinds.values():
            if b['status']=='CURRENT':b['score']=active['chips']
    handtypes={k:fields(h,_F_HANDTYPE) for k,h in sorted(p['hands'].items()) if h.get('visible')}
    eye=active.get('eye_hands') or []
    for k in eye:
        if k in handtypes and (not isinstance(eye,dict) or eye[k]):handtypes[k]['eye_used']=True
    usage_raw=p.get('consumable_usage')
    usage=fields(usage_raw,tuple(k for k in usage_raw if k.startswith('c_'))) if isinstance(usage_raw,dict) and usage_raw else {}
    # 'won' is for the independent final-transition referee, excluded by tokens().
    return dict(schema=SCHEMA,state=phase,deck=run['back'],stake=run['stake'],won=bool(run['won']),
                money=g['dollars'],ante_num=g['ante'],round_num=g['round'],
                round=fields(r,_F_ROUND)|{'chips':g['chips']},
                board=fields(g,_F_BOARD)|fields(run,_F_WIN_ANTE)|fields(p,_F_PILES),
                blinds=blinds,current=current,hands=handtypes,redeemed=sorted(p.get('vouchers') or []),tags=list(p.get('tags') or []),
                usage=usage,
                opened=fields(pack,_F_OPENED),last_score=fields(p.get('last_score'),_F_LAST_SCORE),
                catalog=deck_catalog(p['deck'], any(c['hidden'] for c in area['hand'])),history=[],**area)

def tokens(v):
    """(zone, object fields) in canonical order. Slot numbers are local, never card IDs."""
    rows=[('board',fields(v,_F_BOARD_TOP)|v['board']),('round',v['round'])]
    if v['current']:rows.append(('current',v['current']))
    if v['opened']:rows.append(('opened',v['opened']))
    if v['last_score']:rows.append(('last_score',v['last_score']))
    rows.extend(('blind',b) for b in v['blinds'].values())
    rows.extend(('handtype',dict(key=k,**h)) for k,h in v['hands'].items())
    rows.extend(('redeemed',{'key':k}) for k in v['redeemed'])
    rows.extend(('tag',{'key':k,'slot':i}) for i,k in enumerate(v['tags']))
    rows.extend(('usage',{'key':k,'count':v['usage'][k]}) for k in sorted(v['usage']))
    rows.extend(('catalog',c) for c in v['catalog'])
    for zone in AREAS:rows.extend((zone,{'slot':i,**c}) for i,c in enumerate(v[zone]))
    for age,(event,items) in enumerate(reversed(v['history'])):
        rows.append(('event',dict(age=age,**event)))
        rows.extend(('event_card',dict(age=age,**c)) for c in items)
    return rows
