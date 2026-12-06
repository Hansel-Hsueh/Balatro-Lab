"""Black deck, white stake demonstration policy v1; consumes projected public views only."""
from functools import lru_cache
from collections import defaultdict
from copy_score import score
from native_hand_preview import visible_scores, R, arguments
from native_market_preview import front
from balatro_round_preview import choose_tactic

# Prices below are relative build utility, not item rarity. Discount redundant roles.
ROLES = {}
def group(role, val, names):
    for name in names.split(): ROLES['j_'+name] = role, val

group('add', 13, 'abstract fibonacci half fortune_teller trousers shoot_the_moon bootstraps supernova swashbuckler flash')
group('add', 10, 'gros_michel raised_fist green_joker smiley onyx_agate walkie_talkie misprint scholar popcorn ride_the_bus')
group('add', 6, 'jolly mad zany droll mystic_summit joker even_steven wrathful_joker greedy_joker lusty_joker gluttenous_joker')
group('chip', 14, 'stuntman bull blue_joker wee')
group('chip', 10, 'runner arrowhead scary_face odd_todd square castle ice_cream banner')
group('chip', 7, 'sly clever crafty wily devious')
group('x', 19, 'cavendish blueprint brainstorm baseball hologram constellation madness')
group('x', 14, 'card_sharp blackboard acrobat ramen duo photograph ancient triboulet')
group('x', 9, 'stencil trio order tribe seeing_double bloodstone lucky_cat vampire')
group('econ', 14, 'rocket golden mail riff_raff gift to_the_moon cloud_9')
group('econ', 9, 'business reserved_parking rebate chaos trading')
group('tool', 16, 'burglar burnt spare_trousers hanging_chad')
group('tool', 9, 'juggler drunkard shortcut four_fingers smeared dusk')
PLANET=dict(zip('pluto mercury uranus venus saturn jupiter earth mars neptune'.split(),
                ('High Card','Pair','Two Pair','Three of a Kind','Straight','Flush','Full House','Four of a Kind','Straight Flush')))

def joker(c,others,v):
    k=c.get('key');role,val=ROLES.get(k,('other',2));keys=[j.get('key') for j in others]
    n=sum(ROLES.get(i,('',0))[0]==role for i in keys);ante=v['ante_num']
    if role in ('add','chip'):val+=5*(not n)-3.5*n
    if role=='econ':val+=4*(ante<4)-2*n-1.6*max(0,ante-4)
    if role=='x':val-=5*(ante==1 and not keys)
    if k in ('j_photograph','j_hanging_chad') and {'j_photograph','j_hanging_chad'} & set(keys):val+=9
    if k=='j_madness' and keys:val-=18
    if k in ('j_blueprint','j_brainstorm') and not keys:val-=12
    val+=min(12,c.get('mult',0)*.33)+min(10,c.get('chips',0)*.05)+max(0,c.get('x_mult',1)-1)*4
    if k in ('j_hologram','j_constellation','j_trousers','j_supernova','j_burnt','j_wee','j_square','j_bootstraps'):val+=4
    if k=='j_riff_raff' and len(keys)<=2:val+=9
    return val+{'holo':10,'foil':8,'negative':7,'polychrome':10}.get(c.get('edition'),0)

def consumable(k,v):
    kind=PLANET.get(k[2:]);money=v['money']
    if kind:
        return {'Flush':7,'Two Pair':8,'Pair':9,'Straight':6,'Full House':6,'High Card':4}.get(kind,2)+min(7,v['hands'].get(kind,{}).get('played',0)*.5)
    return {'c_hermit':min(money,20)*.95,'c_temperance':min(50,sum(j.get('sell_cost',0) for j in v['jokers']))*.85,'c_judgement':14 if len(v['jokers'])<v['board']['joker_slots'] else 0,'c_black_hole':20,'c_soul':25,'c_empress':7,'c_heirophant':6,'c_chariot':7,'c_justice':8,'c_high_priestess':7,'c_emperor':6,'c_wheel_of_fortune':5}.get(k,0)

# Six representative, attainable hands for evaluating marginal shop upgrades. These
# are synthetic probes, not the actual draw pile or the contents of a booster.
PROBES=[('Pair',[11,11,8,6,4,12,3,2],3),('Two Pair',[10,10,8,8,4,13,3,2],15),('Flush',[14,12,9,7,3,10,6,2],31),('Straight',[10,9,8,7,6,13,3,2],31),('Full House',[12,12,12,8,8,10,3,2],31)]

def portfolio(v,js):
    import math
    ranks=['Spades','Hearts','Diamonds','Clubs'];levels=v['hands'];parts=[]
    lineup=[dict(j,bonus=j.get('chips',0)) if 'chips' in j else j for j in js];b=v['board']
    for kind,rs,mask in PROBES:
        hand=[dict(key='c_base',rank=R[r-2],suit=ranks[0 if kind=='Flush' and i<5 else i%4]) for i,r in enumerate(rs)]
        world=dict(deck=v['deck'],money=v['money'],discards=2,hands=2,draw_n=38,levels=levels,hand=hand,jokers=lineup,joker_limit=b['joker_slots'],skips=b['skips'],played_hands={'Pair':1},hands_played=1)
        pts=score(world,mask)[0];parts.append((math.log(max(1,pts)),1.1 if kind=='Pair' else .9 if kind in ('Two Pair','Flush') else .55))
    return sum(q*w for q,w in parts)/sum(w for _,w in parts)

def market(v,choices):
    owned=v['jokers'];money=v['money'];ante=v['ante_num'];slots=v['board']['joker_slots'];room=slots-len(owned)
    strength=[joker(j,owned[:i]+owned[i+1:],v) for i,j in enumerate(owned)]
    cache={}
    def power(line):
        key=tuple(id(j) for j in line)
        if key not in cache:cache[key]=portfolio(v,line)
        return cache[key]
    def bid(c,line):
        gain=power(line+[c])-power(line)
        return .68*joker(c,line,v)+17*gain
    def utility(a):
        op=a.op
        if op in ('NextRound','SkipPack','SelectBlind','CashOut'):return 0
        if op=='Reroll':return 1 if money>=max(12,25-2*max(0,ante-5))+v['round']['reroll_cost'] or (ante>=7 and money>=13) else -2
        if op=='SkipBlind':return 2 if ante==1 and v['blinds'][v['board']['blind_on_deck']].get('tag')=='tag_investment' else -3
        if not a.targets:return -90
        zone,i=a.targets[0];c=v[zone][i];k=c.get('key','');cost=c.get('cost',0);price=cost*(.65 if money-cost>=25 or ante>=7 else 1.15)
        if op=='SellCard' and zone=='jokers':
            if v['state']=='SELECTING_HAND' and v['current'].get('key')=='bl_final_leaf' and not v['current'].get('disabled'):return 70-strength[i]
            if v['state']=='SHOP' and room==0:
                line=owned[:i]+owned[i+1:];alts=[bid(j,line)-bid(c,line)-.35*j['cost'] for j in v['shop'] if j.get('set')=='Joker' and j['cost']<=money+c.get('sell_cost',0)]
                delta=max(alts,default=-99)
                if delta>2:return 35+delta
            return -90
        if op=='SwapJokersRight' and v['state']=='SHOP':
            def pos(j):return 0 if j.get('key')=='j_blueprint' else 2 if ROLES.get(j.get('key'),('',))[0]=='x' or j.get('edition')=='polychrome' else 1
            return 40 if pos(c)>pos(owned[i+1]) else -90
        if op=='RedeemVoucher':return {'v_grabber':29,'v_nacho_tong':29,'v_paint_brush':21,'v_wasteful':16,'v_telescope':18,'v_clearance_sale':18}.get(k,0)-price
        if op=='OpenBooster':return (17 if 'buffoon' in k and room else 10 if 'celestial' in k and (money>=19 or ante>=5) else 9 if 'arcana' in k and money>22 else -4)-price
        if op in ('PickPackCard','BuyCard','BuyAndUse','UseConsumable'):
            if c.get('set')=='Joker':return bid(c,owned)-price-4*(op=='BuyCard' and room==1)-max(2,5*(money-cost<15 and len(owned)>=2))
            x=consumable(k,v)
            if op=='BuyCard':return -3 # use immediately or leave in shop
            if op=='UseConsumable':return 26+x if x else -10
            return x-price-(6 if op=='BuyAndUse' and money-cost<20 and ante<6 else 2 if op=='BuyAndUse' else .1)
        return -90
    return max(choices,key=utility),utility

@lru_cache(4096)
def masks(choices):return tuple(sum(1<<i for _,i in a.targets) for a in choices)

def round_move(v,choices):
    hand=v['hand'];r=v['round'];b=v['board'];active=next(x for x in v['blinds'].values() if x['status']=='CURRENT');need=max(1,active['score']-r['chips']);hands=r['hands_left'];ds=r['discards_left']
    js=[dict(j,**({'bonus':j['chips']} if 'chips' in j else {})) for j in v['jokers']]
    world=dict(deck=v['deck'],stake=v['stake'],ante=v['ante_num'],round=v['round_num'],current=active['key'],blind=active['score'],disabled=v['current'].get('disabled'),levels=v['hands'],played_hands={k:h.get('played_this_round',0) for k,h in v['hands'].items()},hand=hand,jokers=js,money=v['money'],chips=r['chips'],hands=hands,discards=ds,hands_played=r['hands_played'],discards_used=r['discards_used'],base_hands=3,joker_limit=b['joker_slots'],draw_n=b['deck_size'],total_n=sum(c['count'] for c in v['catalog']),pchance=b['probabilities_normal'],skips=b['skips'])
    plays=tuple(a for a in choices if a.op=='PlayHand');ms=masks(plays);rows=visible_scores(world,list(ms),2)
    if rows is None:rows=[(m,score(world,m)[0],0,0,0) for m in ms]
    def worth(row):
        m,s,*_=row
        held=sum(hand[i].get('seal')=='Blue' or hand[i].get('key')=='m_gold' for i in range(len(hand)) if not m>>i&1)
        return (s>=need,held if s>=need else 0,s, -m.bit_count() if s>=need else m.bit_count())
    chosen=max(rows,key=worth);play=plays[ms.index(chosen[0])];s=chosen[1]
    if s>=need:return play
    disc=tuple(a for a in choices if a.op=='Discard')
    args=arguments(world)
    if args and disc and all('remaining' in c for c in v['catalog']):
        pool=sorted(front(c) for c in v['catalog'] for _ in range(c['remaining']))
        if len(pool)==b['deck_size']:
            dm=masks(disc);swap,m=choose_tactic(*args,pool,(False,chosen[0]),list(ms),list(dm),6,16)
            return disc[dm.index(m)] if swap else plays[ms.index(m)]
    if not ds:return play
    # Draw toward a made hand; four to a flush or open straight beats a lone pair.
    ranks=defaultdict(list);suits=defaultdict(list);hidden=[]
    for i,c in enumerate(hand):
        if c.get('hidden'):hidden.append(i)
        elif c.get('rank') in R:
            ranks[R.index(c['rank'])+2].append(i);suits[c['suit']].append(i)
    patterns=[]
    def add(kind,keep,quality):
        h=v['hands'].get(kind,{})
        patterns.append((quality+min(2,.45*(h.get('level',1)-1)),set(keep)))
    for inds in suits.values():
        if len(inds)<5:add('Flush',inds,len(inds)+.35)
    pairs=sorted(ranks.values(),key=len,reverse=True)
    for group in pairs:add('Three of a Kind',group,len(group)+.28)
    if len(pairs)>=2 and len(pairs[1])>=2:add('Full House',pairs[0]+pairs[1],4.45)
    for lo in range(1,11):
        keep=[ranks[n if n>1 else 14][0] for n in range(lo,lo+5) if ranks.get(n if n>1 else 14)]
        if len(keep)==4:add('Straight',keep,4.23)
    _,keep=max(patterns or [(0,set())],key=lambda x:x[0]);disc=[a for a in choices if a.op=='Discard']
    if not disc:return play
    if s>=need/max(1,hands)*(.83 if hands>1 else 1) and s>=100 and not hidden:return play
    def draw(a):return sum(-8 if i in keep else 1.5 if i in hidden else 1-.25*(hand[i].get('seal')=='Blue' or hand[i].get('key')=='m_steel') for _,i in a.targets)
    return max(disc,key=draw)

def decide(v,choices):
    if v['state']=='SELECTING_HAND':
        extras=[a for a in choices if a.op in ('UseConsumable','SellCard')]
        if extras:
            a,val=market(v,extras)
            if val(a)>0:return a
        return round_move(v,choices)
    return market(v,choices)[0]
