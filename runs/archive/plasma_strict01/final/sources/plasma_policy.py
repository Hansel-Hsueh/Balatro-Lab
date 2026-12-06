"""A deterministic, public-information Plasma policy with learnable tradeoffs.
Never receives a run object/seed, snapshots, future store items or observed RNG.
"""
import math,itertools
from collections import Counter,defaultdict
from agent import blind,rank,nominal,HANDS,BASE,PLANETS,TAROT_TARGETS

FEATURES=("reserve","panic","reroll","chip_bid","growth_bid","econ_bid","xmult_bid",
          "planet_bid","pack_bid","eternal_cost","discard","straight","flush","skip","tarot","sale")
D=len(FEATURES)
def scale(z):return math.exp(.45*float(z))
SINGLE={'j_stuntman':250,'j_blue_joker':82,'j_banner':65,'j_ice_cream':74,'j_castle':62,'j_wee':75,
        'j_odd_todd':56,'j_even_steven':3,'j_walkie_talkie':30,'j_scary_face':54,'j_arrowhead':70,
        'j_square':48,'j_hiker':60,'j_stone':27,'j_crafty':40,'j_wily':50,'j_sly':44,
        'j_runner':74,'j_devious':42,'j_clever':42,'j_gluttenous_joker':2,'j_bull':82}
ECON={'j_rocket':4.2,'j_to_the_moon':4,'j_mail':4.3,'j_cloud_9':4.2,'j_golden':4,
      'j_mime':1.6,'j_delayed_grat':2.8,'j_faceless':2,'j_golden_ticket':1.6,'j_business':2.7,
      'j_trading':4,'j_egg':1,'j_chaos':3.5,'j_rough_gem':2,'j_riff_raff':4.4,'j_reserved_parking':1.8}
SCALING={'j_runner':5.3,'j_castle':4.2,'j_wee':5.8,'j_hiker':2.1,'j_square':2.0,'j_constellation':5.4,
         'j_hologram':6.8,'j_vampire':3.3,'j_spare_trousers':3,'j_ride_the_bus':2,
         'j_campfire':3.5,'j_lucky_cat':2.6,'j_bootstraps':2.3,'j_throwback':2.8}
MULT={'j_joker':4,'j_half':20,'j_popcorn':14,'j_misprint':11,'j_fibonacci':18,'j_wrathful_joker':8,
      'j_green_joker':15,'j_red_card':19,'j_lusty_joker':8,'j_greedy_joker':8,'j_onyx_agate':15,
      'j_swashbuckler':15,'j_abstract':13,'j_fortune_teller':14,'j_spare_trousers':19,
      'j_shoot_the_moon':13,'j_ride_the_bus':16,'j_supernova':14,'j_smiley':12,'j_gros_michel':15,
      'j_bootstraps':22,'j_erosion':12,'j_even_steven':10,'j_mystic_summit':9}
XM={'j_cavendish':3.,'j_card_sharp':2.35,'j_blackboard':1.8,'j_acrobat':2.,'j_ramen':1.9,'j_duo':1.85,
    'j_order':1.75,'j_tribe':1.8,'j_trio':1.6,'j_family':1.4,'j_stencil':2.4,'j_drivers_license':1.3,
    'j_photograph':1.9,'j_throwback':2.,'j_constellation':2.,'j_hologram':2.4,'j_lucky_cat':1.6,
    'j_campfire':2.,'j_bloodstone':1.6,'j_ancient':1.95,'j_steel_joker':1.65,'j_baron':1.55,
    'j_vampire':1.8,'j_obelisk':1.4,'j_baseball':1.7,'j_flower_pot':1.4}
COPY={'j_blueprint','j_brainstorm'}
EASY={'Straight':1.,'Flush':.92,'Two Pair':.84,'Pair':.7,'High Card':.54,'Three of a Kind':.54,'Full House':.5}
SAFE_TAGS={'Investment Tag','Economy Tag','Coupon Tag','Negative Tag','Rare Tag','Uncommon Tag','Foil Tag','Holographic Tag','Polychrome Tag','Double Tag','Juggle Tag','Handy Tag','Speed Tag','Garbage Tag','D6 Tag','Boss Tag'}
SEQS=[(14,2,3,4,5)]+[tuple(range(i,i+5)) for i in range(2,11)]

def positive(v):return max(0.,v)
def joker_val(c,v,z,others):
    k=c['key'];a=v['ante_num'];m=v['money'];early=(9-min(8,a))/8
    chip=SINGLE.get(k,0)
    if k=='j_bull':chip=max(70,2*m+38)
    if k=='j_runner':chip+=16*v['hands'].get('Straight',{}).get('played',0)
    if k=='j_square':chip+=max(0,(v['round_num'] or 0)-4)*2.2
    if k=='j_marble':chip=32
    if k=='j_ice_cream':chip=max(45,chip-(a-1)*3)
    if k=='j_stuntman' and k in others:chip*=.82
    flat=MULT.get(k,0)
    nx=sum(s in XM for s in others)
    raw=(chip/30*scale(z[3])+max(0,math.log2(XM.get(k,1)))*(1.6+.35*a+1.1*nx)*scale(z[6])
         +flat/15*(.75+.68*nx)+SCALING.get(k,0)*early*scale(z[4])
         +ECON.get(k,0)*(.55+early-.003*min(100,m))*scale(z[5]))
    if k=='j_blueprint' or k=='j_brainstorm':raw=8.5+min(3,len(others))
    if k=='j_hanging_chad':raw=6.2+6*('j_photograph' in others)
    if k=='j_photograph':raw+=8*('j_hanging_chad' in others)
    if k=='j_sock_and_buskin':raw+=2.2+3*('j_photograph' in others)
    if k=='j_troubadour' or k=='j_juggler':raw+=2.1 if a<5 else 1.2
    if k in ('j_shortcut','j_four_fingers'):raw+=2+1.5*('j_runner' in others)
    if k=='j_burglar':raw+=5+.35*a
    if k=='j_dusk':raw+=2.5
    if k=='j_burnt':raw+=5.5*early+2
    if k=='j_space':raw+=2*early+1
    if k=='j_perkeo':raw+=4
    if k in ('j_credit_card','j_diet_cola','j_luchador'):raw+=.45
    if k=='j_dna' and 'j_hologram' in others:raw+=3
    if k=='j_ceremonial' and not c['eternal']:raw-=2
    raw+=dict(FOIL=2.7,HOLO=1.1,HOLOGRAPHIC=1.1,POLYCHROME=3.,NEGATIVE=3.8).get(c['edition'],0)
    return raw
def planet_val(key,v,z):
    typ=PLANETS.get(key[2:],'');h=v['hands'].get(typ,{})
    if typ not in EASY:return .15
    held=max(0,h.get('chips',0)-BASE[HANDS.index(typ)][0])
    focus=.85*math.log1p(held/22)+.23*math.log1p(h.get('played',0))
    return scale(z[7])*(EASY[typ]*3.1+focus+(.6+z[11]*.35 if typ=='Straight' else z[12]*.35 if typ=='Flush' else 0))
def card_val(c,v,z,keys):
    k=c['key'];a=v['ante_num']
    if c['kind']=='JOKER':return joker_val(c,v,z,keys)
    if c['kind']=='PLANET':return planet_val(k,v,z)
    if k=='c_hermit':return min(7.,v['money']/3.)*scale(z[14])
    if k=='c_temperance':return min(7.,sum(j['sell'] for j in v['jokers'])/3.)*scale(z[14])
    if k=='c_judgement':return (4.5 if len(keys)<4 else .4)*scale(z[14])
    if k=='c_wraith':return 4 if v['money']<8 and len(keys)<4 else -.5
    if k in ('c_black_hole','c_soul'):return 12.
    if k in ('c_fool','c_high_priestess','c_emperor'):return 2.4
    if k in ('c_death','c_justice','c_devil','c_chariot','c_empress','c_heirophant'):return 1.4+min(8,a)*.07
    if k in ('v_seed_money','v_money_tree'):return 6 if v['money']>=24 and a<=6 else 1.0
    if k in ('v_grabber','v_nacho_tong'):return 6+.4*a
    if k in ('v_telescope','v_crystal_ball','v_paint_brush','v_palette','v_wasteful','v_retcon','v_directors_cut','v_liquidation','v_clearance_sale','v_overstock_norm','v_overstock_plus'):return 2 if k in ('v_retcon','v_directors_cut','v_crystal_ball') else 4.8
    if c['kind'] in ('DEFAULT','ENHANCED'):
        return 1.5*('j_hologram' in keys)+dict(BONUS=1.6,GLASS=2.,STEEL=2.2,GOLD=2.8).get(c['enh'],0)+dict(FOIL=2.,HOLOGRAPHIC=1.,POLYCHROME=2.3).get(c['edition'],0)+2.5*(c.get('seal')=='BLUE')
    return .32

def _plays(v,keys):
    h=v['hand'];n=len(h);r=[rank(c) for c in h];sc=[nominal(c) for c in h]
    g=defaultdict(list);s=defaultdict(list)
    for i,c in enumerate(h):
        if r[i]:g[r[i]].append(i);s[c['suit']].append(i)
    sets=set();forced=next((i for i,c in enumerate(h) if c['selected']),None)
    def add(x):
        ix=tuple(sorted(set(x)))
        if not (1<=len(ix)<=5):return
        if forced is not None and forced not in ix:
            if len(ix)==5:return
            ix=tuple(sorted((*ix,forced)))
        sets.add(ix)
    for i in range(n):add((i,))
    by=lambda a:sorted(a,key=lambda i:(sc[i],i),reverse=True)
    groups=[by(ix) for ix in g.values()]
    for ix in groups:
        for k in range(2,min(5,len(ix))+1):add(ix[:k])
    for ix,iy in itertools.combinations([u for u in groups if len(u)>=2],2):
        add(ix[:2]+iy[:2])
        if len(ix)>=3:add(ix[:3]+iy[:2])
        if len(iy)>=3:add(iy[:3]+ix[:2])
    fours='j_four_fingers' in keys; shortcut='j_shortcut' in keys
    for ix in s.values():
        if len(ix)>=(4 if fours else 5):add(by(ix)[:5])
    if shortcut or fours:
        for rr in itertools.combinations(sorted(g),4 if fours else 5):
            if max((b-a for a,b in zip(rr,rr[1:])),default=0)<=(2 if shortcut else 1):add([by(g[x])[0] for x in rr])
    for seq in SEQS:
        if all(q in g for q in seq):add([by(g[q])[0] for q in seq])
    add(by(range(n))[:5])
    # Harmless kickers can cycle useless cards or scale Square; do not always force them.
    if 'j_square' in keys or 'j_wee' in keys:
        for ix in list(sets):
            if len(ix)<4:add(list(ix)+[i for i in by(range(n))[::-1] if i not in ix][:4-len(ix)])
    return sorted(sets),r,sc,g,s,forced

def tactic(v,z,keys):
    h=v['hand'];ixs,r,nom,g,s,forced=_plays(v,keys);bl=blind(v);boss=bl.get('name');hands=v['round']['hands_left'];discs=v['round']['discards_left']
    target=bl.get('score') or 1;left=max(1,target-v['round']['chips']);jlist=[c['key'] for c in v['jokers'] if not c['debuff'] and not c['hidden']]
    # Entirely visible, deliberately approximate; no runtime call to preview future RNG.
    eff=list(jlist)
    for i,k in enumerate(jlist):
        if k=='j_blueprint' and i+1<len(jlist):eff[i]=jlist[i+1]
        if k=='j_brainstorm' and jlist:eff[i]=jlist[0]
    cnt=Counter(eff);out=[];N=len(h);fours='j_four_fingers' in keys;straight_gap=2 if 'j_shortcut' in keys else 1
    nmin=4 if fours else 5;phase=v['ante_num'];basechips=250*cnt['j_stuntman']+2*v['money']*cnt['j_bull']+80*cnt['j_blue_joker']+max(15,95-v['round_num']*3)*cnt['j_ice_cream']+30*discs*cnt['j_banner']+(4+4*v['round_num'])*cnt['j_castle']+(1+15*v['hands'].get('Straight',{}).get('played',0))*cnt['j_runner']+(1+3*v['round_num'])*cnt['j_square']+4*v['round_num']*cnt['j_wee']+50*sum(c['edition']=='FOIL' for c in v['jokers'])
    for ix in ixs:
        counts=Counter(r[i] for i in ix if r[i]);m=sorted(counts.values(),reverse=True) or [0]
        rr=sorted(counts);flush=len(ix)>=nmin and max(Counter(h[i]['suit'] for i in ix if r[i]).values(),default=0)>=nmin
        sr=(sorted([1 if u==14 else u for u in rr]),rr)
        straight=any(any(all(0<y-x<=straight_gap for x,y in zip(seq,seq[1:])) for seq in itertools.combinations(ar,nmin)) for ar in sr) if len(rr)>=nmin else False
        t=11 if flush and m[0]>=5 else 10 if flush and m==[3,2] else 9 if m[0]>=5 else 8 if straight and flush else 7 if m[0]==4 else 6 if m==[3,2] else 5 if flush else 4 if straight else 3 if m[0]==3 else 2 if m[:2]==[2,2] else 1 if m[0]==2 else 0
        scored=list(ix) if t>=4 and t!=7 else [i for i in ix if counts[r[i]]>=2] if t else [max(ix,key=lambda i:r[i])]
        scored=sorted(set(scored)|{i for i in ix if h[i]['enh']=='STONE'})
        typ=HANDS[t];ph=v['hands'].get(typ,{});hc=ph.get('chips',BASE[t][0])+basechips;mult=ph.get('mult',BASE[t][1]);photo=False
        hc+=(44*cnt['j_sly'] if m[0]>=2 else 0)+(50*cnt['j_wily'] if m[0]>=3 else 0)+(80*cnt['j_devious'] if straight else 0)+(80*cnt['j_crafty'] if flush else 0)+(80*cnt['j_clever'] if sum(x>=2 for x in m)>=2 else 0)
        for ii,i in enumerate(scored):
            if h[i]['debuff']:continue
            face=r[i] in (11,12,13) or 'j_pareidolia' in keys
            reps=1+2*cnt['j_hanging_chad']*(ii==0)+cnt['j_sock_and_buskin']*face+cnt['j_dusk']*(hands==1)+(h[i].get('seal')=='RED')
            chip=nom[i]+30*face*cnt['j_scary_face']+50*(h[i]['suit']=='S')*cnt['j_arrowhead']+31*(r[i] in (14,3,5,7,9))*cnt['j_odd_todd']+10*(r[i] in (4,10))*cnt['j_walkie_talkie']
            hc+=chip*reps
            mult+=reps*(4*(h[i]['enh']=='MULT')+2*(h[i]['enh']=='LUCKY')+4*(r[i] in (2,4,6,8,10))*cnt['j_even_steven']+8*(r[i] in (2,3,5,8,14))*cnt['j_fibonacci'])
            mult*=2**(min(8,reps)*(h[i]['enh']=='GLASS'))
            if face and not photo:mult*=2**(min(8,reps)*cnt['j_photograph']);photo=True
        held=[h[i] for i in range(N) if i not in ix and not h[i]['debuff']]
        for c in held:
            if c['enh']=='STEEL' or (c['rank']=='K' and cnt['j_baron']):mult*=1.5**(1+cnt['j_mime'])
        for k in eff:
            if k=='j_photograph' or k=='j_baron':continue
            if k in MULT:mult+=MULT[k]
            if k in XM:
                x=XM[k]
                if k=='j_order':x=3 if straight else 1
                if k=='j_tribe':x=2 if flush else 1
                if k=='j_duo':x=2 if m[0]>=2 else 1
                if k=='j_trio':x=3 if m[0]>=3 else 1
                if k=='j_family':x=4 if m[0]>=4 else 1
                if k=='j_card_sharp':x=3 if ph.get('played_this_round',0) else 1
                if k=='j_acrobat':x=3 if hands==1 else 1
                if k=='j_blackboard':x=3 if all(q['suit'] in ('S','C') for q in held) else 1
                if k=='j_stencil':x=max(1,v['jokers_limit']-len(jlist)+cnt['j_stencil'])
                mult*=x
        pts=max(1,((hc+mult)//2)**2)
        if (boss=='The Eye' and ph.get('played_this_round',0)) or (boss=='The Psychic' and len(ix)!=5) or (boss=='The Mouth' and any(j!=typ and vi.get('played_this_round',0) for j,vi in v['hands'].items())):pts=.05
        if boss=='The Flint':pts*=.61
        score=math.log(max(.00001,pts/left))
        bias=score+.09*(len(ix)-len(scored))*(pts<left)+.15*(t==4 and 'j_runner' in keys)+.10*(len(ix)==4 and 'j_square' in keys)
        # If several plays clear the target, prefer seeing blue seals/gold cards in held hand.
        if pts>=left:bias=min(2.,score)*.3+2.8+.5*sum(c.get('seal')=='BLUE' or c['enh']=='GOLD' for c in held)
        out.append((bias,'play',{'cards':list(ix)},pts))
    best=max(out,key=lambda e:e[0]);best_score=best[3]
    if discs>0 and best_score<left and N:
        keeps=[]
        for suit,inds in s.items():
            if 2<=len(inds)<=4:
                strength=(.48+len(inds)*.19+.013*v['hands'].get('Flush',{}).get('chips',35)+.22*z[12]+.20*fours)
                keeps.append((inds,strength))
        for seq in SEQS:
            seen=[q for q in seq if q in g]
            if len(seen) in (3,4):
                valseq=.24+.19*len(seen)+.012*v['hands'].get('Straight',{}).get('chips',30)+.28*z[11]+.2*('j_runner' in keys)
                keeps.append(([g[q][0] for q in seen],valseq))
        for vals in g.values():
            if len(vals)>=2:keeps.append((vals,.9+.12*len(vals)+.008*v['hands'].get('Three of a Kind',{}).get('chips',30)))
        # Save hands for scoring / end-of-blind income. Discards not useful for an easy one-shot.
        if keeps and best_score<left/(max(1,hands-.7)) * (1.95+.5*math.tanh(z[10])):
            keep,quality=max(keeps,key=lambda q:q[1]);rest=sorted(set(range(N))-set(keep),key=lambda i:(h[i].get('seal')=='BLUE',h[i]['enh'] in ('GOLD','STEEL'),nom[i],i))
            ix=rest[:5]
            if forced is not None and forced not in ix:ix=([forced]+ix)[:5]
            if ix:out.append((best[0]+.45+.12*quality,'discard',{'cards':sorted(ix)},0))
    return [(u,m,p) for u,m,p,_ in out]

def options(v,z):
    j=v['jokers'];keys=[c['key'] for c in j if not c['hidden']];kset=set(keys);nj=len(j);a=v['ante_num'];cash=v['money'];st=v['state'];out=[]
    def add(s,m,**p):out.append((float(s),m,p))
    if st=='BLIND_SELECT':
        add(1,'select');b=blind(v,'SELECT');tag=b.get('tag_name')
        if b.get('type') in ('SMALL','BIG') and tag in SAFE_TAGS:
            val=-1. if tag not in ('Investment Tag','Coupon Tag','Economy Tag','Negative Tag') else (2.0 if tag=='Investment Tag' and a<=2 else 1.5 if tag=='Economy Tag' and cash>=18 else .4 if tag=='Negative Tag' else .1)
            add(val+.5*z[13],'skip')
    elif st=='SELECTING_HAND':out=tactic(v,z,kset)
    elif st=='ROUND_EVAL':add(1,'cash_out')
    elif st=='SHOP':
        add(0,'next_round')
        reserve=min(32,max(6,23+6*z[0])) * (1 if a<=6 else .7 if a==7 else .24)
        econpress=max(0,1-cash/max(1,reserve)); need=max(0,1.5+.45*(a-2)-sum(max(.15,joker_val(c,v,z,set(keys)-{c['key']}))/4.4 for c in j))
        liquid=.41+.55*econpress+.20*(cash<10 and a<=4)
        rc=v['round']['reroll_cost']
        if cash>=rc and cash>=max(7,reserve+3-2*need):add(.35*math.log1p(max(0,cash-reserve)) +.60*need+.5*z[2]-.40*(rc-4)-.6,'reroll')
        if len(j)>1 and not any(c['hidden'] for c in j):
            def ordkey(pair):
                i,c=pair;k=c['key']
                if k=='j_brainstorm':return 99.
                if k=='j_blueprint':return -101.
                if 'j_blueprint' in kset or 'j_brainstorm' in kset:
                    strengths={'j_hanging_chad':13 if 'j_photograph' in kset else 4,'j_photograph':12,'j_stuntman':9,'j_bull':min(11,cash/10+2),'j_runner':7}
                    if k in strengths:return -40-strengths[k]
                return 2 if k in XM else 0
            seq=[i for i,_ in sorted(enumerate(j),key=ordkey)]
            if seq!=list(range(len(j))):add(18,'rearrange',jokers=seq)
        held=[joker_val(c,v,z,set(keys)-{c['key']}) for c in j]
        for area,field in [('shop','card'),('packs','pack'),('vouchers','voucher')]:
            for i,c in enumerate(v[area]):
                k=c['key'];price=c['buy']
                if price>cash:continue
                neg=c['edition']=='NEGATIVE'; jk=c['kind']=='JOKER'
                if area=='packs':
                    if 'buffoon' in k:val=(4.7 if nj<=2 else 3.6+1.05*need if nj==3 else 1.4 if nj>=v['jokers_limit'] else 2.9)
                    elif 'celestial' in k:val=2.7+.26*a+.65*('v_telescope' in v.get('used_vouchers',[]))
                    elif 'arcana' in k:val=1.9+.7*(cash>=20)+.18*a
                    elif 'standard' in k:val=1.1+2*('j_hologram' in kset)+1.1*(cash>=30)
                    else:val=1.7
                    val=(val+.75*('mega' in k)+.25*('jumbo' in k))*scale(z[8])
                else:val=card_val(c,v,z,kset)
                if jk:
                    val+=.65*min(2,need)*scale(z[1])
                    if nj>=3 and not neg:val-=1.8+.48*max(0,nj-3)
                    if c['eternal'] and not neg:val-=.85*scale(z[9])*(1.4 if nj>=3 else 1.)
                elif c['kind'] in ('TAROT','SPECTRAL','PLANET') and len(v['consumables'])>=v['consumables_limit']:continue
                u=val-liquid*price-1.1*econpress-1.0
                if jk and nj>=v['jokers_limit'] and not neg:
                    disposable=[(held[t],t) for t,x in enumerate(j) if not x['eternal'] and not x['hidden'] and x['edition']!='NEGATIVE']
                    if disposable:
                        weakest,t=min(disposable)
                        if val+1.8-weakest>1.3*scale(z[15]):
                            add(u-weakest*.65-.3,'sell',joker=t)
                    continue
                add(u,'buy',**{field:i})
    elif st in ('SMODS_BOOSTER_OPENED','PACK_OPENING'):
        add(-1.,'pack',skip=True)
        for i,c in enumerate(v['pack']):
            if c['kind']=='JOKER' and nj>=v['jokers_limit'] and c['edition']!='NEGATIVE':continue
            k=c['key'];p={'card':i}
            if k in TAROT_TARGETS:
                n=TAROT_TARGETS[k]
                if n>len(v['hand']):continue
                ix=sorted(range(len(v['hand'])),key=lambda i:nominal(v['hand'][i]))
                p['targets']=ix[:n] if k=='c_hanged_man' else sorted([ix[0],ix[-1]]) if k=='c_death' else sorted(ix[-n:])
            add(card_val(c,v,z,kset)-.65*c['eternal']+.02,'pack',**p)
    if st in ('SHOP','SELECTING_HAND'):
        for i,c in enumerate(v['consumables']):
            k=c['key'];p={'consumable':i}
            if k in TAROT_TARGETS:
                n=TAROT_TARGETS[k]
                if st!='SELECTING_HAND' or len(v['hand'])<n:continue
                ix=sorted(range(len(v['hand'])),key=lambda i:nominal(v['hand'][i]));p['cards']=ix[:n] if k=='c_hanged_man' else sorted(ix[-n:])
            if k=='c_hermit' and cash<10 and len(v['consumables'])<2 and a<6:continue
            if k in ('c_ankh','c_hex','c_wraith','c_ouija','c_immolate') and (nj>=2 or cash>10):continue
            add(10.,'use',**p)
    return sorted(out,key=lambda c:-c[0])
