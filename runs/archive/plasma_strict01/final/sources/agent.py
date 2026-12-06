"""Portable action-ranking policy. Its only input is a sanitized BalatroBot view."""
import itertools, math, zlib
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np

DIM=128
KINDS="play discard select skip next_round buy_joker buy_other buy_pack voucher reroll sell use pack pass cash_out order".split()
HANDS=["High Card","Pair","Two Pair","Three of a Kind","Straight","Flush","Full House","Four of a Kind","Straight Flush","Five of a Kind","Flush House","Flush Five"]
BASE=[(5,1),(10,2),(20,2),(30,3),(30,4),(35,4),(40,4),(60,7),(100,8),(120,12),(140,14),(160,16)]
CHIPPERS=set("j_stuntman j_blue_joker j_bull j_runner j_castle j_wee j_stone j_ice_cream j_arrowhead j_scary_face j_hiker j_square j_banner j_sly j_wily j_clever j_crafty j_devious j_walkie_talkie j_odd_todd".split())
GROW=set("j_runner j_castle j_wee j_hiker j_square j_hologram j_constellation j_campfire j_vampire j_throwback j_spare_trousers j_red_card".split())
ECON=set("j_rocket j_golden j_mail j_rebate j_trading j_business j_to_the_moon j_cloud_9 j_faceless j_delayed_grat j_gold_ticket".split())
XMULT=set("j_hologram j_cavendish j_acrobat j_duo j_trio j_family j_order j_tribe j_ramen j_blackboard j_constellation j_drivers_license j_card_sharp j_baron j_photograph j_steel_joker j_throwback".split())
PLANETS=dict(zip("pluto mercury uranus venus saturn jupiter earth mars neptune planet_x ceres eris".split(),HANDS))
TAROT_TARGETS={'c_death':2,**{k:1 for k in "c_magician c_empress c_heirophant c_lovers c_chariot c_justice c_strength c_hanged_man c_devil c_tower c_star c_moon c_sun c_world c_aura c_cryptid c_deja_vu c_talisman c_trance c_medium".split()}}
AREAS=('hand','jokers','consumables','shop','vouchers','packs','pack')
def dic(x):return x if isinstance(x,dict) else {}
def visible(raw):
    """Never expose game seed, ordered deck, card IDs, or identity of face-down cards."""
    v={k:raw.get(k) for k in ('state','money','ante_num','round_num','won')}
    v['round']={k:dic(raw.get('round')).get(k,0) for k in ('chips','hands_left','discards_left','reroll_cost')}
    v['hands']={k:{f:h.get(f,0) for f in ('chips','mult','played','played_this_round')} for k,h in dic(raw.get('hands')).items()}
    v['blinds']={k:{f:b.get(f) for f in ('type','status','name','score','tag_name')} for k,b in dic(raw.get('blinds')).items()}
    for name in AREAS:
        area=dic(raw.get(name)); out=[]
        for c in area.get('cards') or []:
            st=dic(c.get('state'));hidden=bool(st.get('hidden'));m=dic(c.get('modifier'))
            val={} if hidden else dic(c.get('value')); cost=dic(c.get('cost'))
            out.append(dict(key='' if hidden else c.get('key',''),kind='' if hidden else c.get('set',''),rank=val.get('rank',''),suit=val.get('suit',''),buy=cost.get('buy',0),sell=cost.get('sell',0),eternal=False if hidden else bool(m.get('eternal')),edition='' if hidden else m.get('edition',''),enh='' if hidden else m.get('enhancement',''),hidden=hidden,debuff=bool(st.get('debuff')),selected=bool(st.get('highlight'))))
        v[name]=out
        v[name+'_limit']=area.get('limit',0)
    return v

def blind(v,status="CURRENT"):
    return next((b for b in v['blinds'].values() if b['status']==status),{})
def rank(c):
    r=str(c['rank']);return 10 if r=='10' else dict(zip("23456789TJQKA",range(2,15))).get(r,0)
def nominal(c):
    r=rank(c)
    return 0 if c['debuff'] else (11 if r==14 else min(10,r))+(30 if c['enh']=='BONUS' else 50 if c['enh']=='STONE' else 0)+(50 if c['edition']=='FOIL' else 0)

def options_hand(v):
    cards=v['hand'];n=len(cards);r=list(map(rank,cards))
    by_rank=defaultdict(list);by_suit=defaultdict(list)
    for i,c in enumerate(cards):
        if r[i]:by_rank[r[i]].append(i);by_suit[c['suit']].append(i)
    sort=lambda ix:sorted(ix,key=lambda i:nominal(cards[i]),reverse=True)
    cand=set()
    def add(ix):
        if 0<len(ix)<=5:cand.add(tuple(sorted(ix)))
    for i in range(n):add([i])
    groups=sorted(by_rank.values(),key=lambda a:(len(a),sum(nominal(cards[i]) for i in a)),reverse=True)
    for group in groups:
        for k in range(2,min(len(group),5)+1):add(sort(group)[:k])
    for a,b in itertools.combinations([g for g in groups if len(g)>1],2):
        add(sort(a)[:2]+sort(b)[:2])
        if len(a)>=3:add(sort(a)[:3]+sort(b)[:2])
        if len(b)>=3:add(sort(a)[:2]+sort(b)[:3])
    for seq in [range(14,9,-1), *[range(i,i-5,-1) for i in range(13,5,-1)], (5,4,3,2,14)]:
        if all(q in by_rank for q in seq):add([sort(by_rank[q])[0] for q in seq])
    for a in by_suit.values():
        if len(a)>=5:add(sort(a)[:5])
    if n>=5:add(sort(range(n))[:5])
    forced=next((i for i,c in enumerate(cards) if c['selected']),None)
    if forced is not None:
        cand.update(tuple(sorted((*ix,forced))) for ix in list(cand) if forced not in ix and len(ix)<5)
        cand={ix for ix in cand if forced in ix}
    keys={c['key'] for c in v['jokers'] if not c['debuff']};res=[]
    for ix in sorted(cand):
        cnt=Counter(r[i] for i in ix if r[i]);m=sorted(cnt.values(),reverse=True) or [0]
        flush=len(ix)==5 and all(r[i] for i in ix) and len({cards[i]['suit'] for i in ix})==1
        straight=len(cnt)==5 and (max(cnt)-min(cnt)==4 or set(cnt)=={14,2,3,4,5})
        t=(11 if flush and m[0]==5 else 10 if flush and m==[3,2] else 9 if m[0]==5 else 8 if straight and flush else 7 if m[0]==4 else 6 if m==[3,2] else 5 if flush else 4 if straight else 3 if m[0]==3 else 2 if m[:2]==[2,2] else 1 if m[0]==2 else 0)
        sc=list(ix) if t in (4,5,6,8,9,10,11) else [i for i in ix if cnt[r[i]]>=2] if t else [max(ix,key=lambda i:r[i])]
        default=BASE[t];h=v['hands'].get(HANDS[t],{}); chips=h.get('chips',default[0])+sum(nominal(cards[i]) for i in sc);mult=h.get('mult',default[1])
        chips+=250*('j_stuntman' in keys)+2*v['money']*('j_bull' in keys)+80*('j_blue_joker' in keys)+60*('j_ice_cream' in keys)+30*v['round']['discards_left']*('j_banner' in keys)
        chips+=50*('j_arrowhead' in keys)*sum(cards[i]['suit']=='S' for i in sc)+30*('j_scary_face' in keys)*sum(r[i] in (11,12,13) for i in sc)
        score=max(1,((chips+mult)//2)**2)
        res.append((score,t,ix))
    # Best representative of each achievable hand type, not a fixed-size flattened table.
    winners={}
    for score,t,ix in res:
        if t not in winners or score>winners[t][0]:winners[t]=(score,t,ix)
    disc=set()
    if v['round']['discards_left']>0:
        for keep in [set(sort(range(n))[:2]),*(set(a) for a in groups[:3]),*(set(a) for a in by_suit.values() if 2<=len(a)<5)]:
            ix=tuple(sorted(sort(set(range(n))-keep)[::-1][:5]))
            if ix and (forced is None or forced in ix):disc.add(ix)
        if forced is not None:disc.add((forced,))
    return list(winners.values()),sorted(disc)

@lru_cache(1024)
def slot(k):return zlib.crc32(k.encode())%48

def candidates(v):
    out=[]; kinds=[]; rows=[]; priors=[]; a=v['ante_num'] or 1; money=v['money'] or 0; j=v['jokers']; nj=len(j)
    def add(kind,method,params,bias=0,nums=(),key=''):
        f=np.zeros(DIM,np.float64);n=KINDS.index(kind);f[n]=1;f[16+n]=min(9,a)/8.;f[32+n]=min(1,money/25.)
        f[48+n]=min(1,nj/5.)
        if nums:f[64:64+len(nums)]=nums
        if key:f[80+slot(key)]=1
        out.append((method,params));kinds.append(kind);rows.append(f);priors.append(float(bias))
    state=v['state']
    if state=='BLIND_SELECT':
        add('select','select',{},2.3)
        b=blind(v,'SELECT');tag=b.get('tag_name') or ''
        # Live BalatroBot can stall on a skip that opens a pack. Exclude those tags.
        if b.get('type') in ('SMALL','BIG') and tag in {'Investment Tag','Economy Tag','Coupon Tag','Foil Tag','Holographic Tag','Polychrome Tag','Negative Tag','Rare Tag','Uncommon Tag','Double Tag','Handy Tag','Garbage Tag','Speed Tag','Juggle Tag','Boss Tag','D6 Tag'}:
            add('skip','skip',{},0.5 if tag in ('Investment Tag','Coupon Tag','Negative Tag') else -1,key=tag)
    elif state=='SELECTING_HAND':
        plays,discards=options_hand(v)
        left=max(1,(blind(v).get('score') or 1)-v['round']['chips']);top=max((p[0] for p in plays),default=1)
        for score,t,ix in plays:
            rel=np.clip(math.log(max(.001,score/left)),-4,2); gap=math.log(max(.0001,score/top));sure=score>=left;seen=v['hands'].get(HANDS[t],{}).get('played_this_round',0)>0
            bias=1.8+.7*rel+2*gap+1.9*sure-2*(seen and blind(v).get('name')=='The Eye')
            add('play','play',{'cards':list(ix)},bias,(rel/4,gap/5,float(sure),t/11,len(ix)/5,v['round']['hands_left']/4,v['round']['discards_left']/3),key=HANDS[t])
        for ix in discards:
            keep=[c for i,c in enumerate(v['hand']) if i not in ix and not c['hidden']]
            draw=max(Counter(c['suit'] for c in keep).values(),default=0)/5
            pair=max(Counter(rank(c) for c in keep).values(),default=0)/4
            p=top/left
            add('discard','discard',{'cards':list(ix)},-1+2*draw+.8*pair-4*(p>=1)+1.3*(p<.25),(0,0,0,0,len(ix)/5,v['round']['hands_left']/4,v['round']['discards_left']/3,draw,pair))
    elif state=='ROUND_EVAL':add('cash_out','cash_out',{})
    elif state=='SHOP':
        add('next_round','next_round',{},.9)
        if money>=v['round']['reroll_cost'] and money>=7:add('reroll','reroll',{},-1.6+min(2,(money-6)/10))
        for area,param in [('shop','card'),('packs','pack'),('vouchers','voucher')]:
            for i,c in enumerate(v[area]):
                if c['buy']>money:continue
                k=c['key'];jk=c['kind']=='JOKER';neg=c['edition']=='NEGATIVE'
                if jk and nj>=v['jokers_limit'] and not neg:continue
                if not jk and area=='shop' and c['kind'] in ('TAROT','PLANET','SPECTRAL') and len(v['consumables'])>=v['consumables_limit']:continue
                kind='buy_joker' if jk else 'buy_pack' if area=='packs' else 'voucher' if area=='vouchers' else 'buy_other'
                val=(1.8+1.1*(nj<2)-.6*(nj>=4)+2*(k in CHIPPERS)+1.1*(k in GROW)+.9*(k in ECON)+.5*(k in XMULT)+1.2*neg-.8*c['eternal'] if jk else
                     1.6+1*('buffoon' in k and nj<4)+.5*('celestial' in k) if area=='packs' else .3 if area=='vouchers' else 1.2 if c['kind']=='PLANET' else .0)
                val-=.17*c['buy']+.45*(money-c['buy']<5)
                add(kind,'buy',{param:i},val,(0,0,0,0,0,0,0,0,0,c['buy']/10,float(c['eternal']),float(k in CHIPPERS),float(k in GROW),float(k in ECON),float(k in XMULT),float(neg)),key=k)
        if nj>=v['jokers_limit'] and any(c['kind']=='JOKER' and c['key'] in CHIPPERS|GROW for c in v['shop']):
            for i,c in enumerate(j):
                if not c['eternal'] and not c['hidden'] and c['key'] not in CHIPPERS|GROW:add('sell','sell',{'joker':i},-.8,key=c['key'])
    elif state in ('SMODS_BOOSTER_OPENED','PACK_OPENING'):
        add('pass','pack',{'skip':True},-1)
        for i,c in enumerate(v['pack']):
            if c['kind']=='JOKER' and nj>=v['jokers_limit'] and c['edition']!='NEGATIVE':continue
            k=c['key'];params={'card':i}
            if k in TAROT_TARGETS:
                n=TAROT_TARGETS[k]
                if len(v['hand'])<n:continue
                params['targets']=list(range(n))
            add('pack','pack',params,1+2*(k in CHIPPERS)+1*(k in GROW)-.5*c['eternal'],key=k)
    if state in ('SELECTING_HAND','SHOP'):
        for i,c in enumerate(v['consumables']):
            k=c['key'];params={'consumable':i}
            if k in TAROT_TARGETS:
                n=TAROT_TARGETS[k]
                if len(v['hand'])<n or state=='SHOP':continue
                params['cards']=list(range(n))
            add('use','use',params,1.7,key=k)
    return out,np.asarray(rows),np.asarray(priors)
