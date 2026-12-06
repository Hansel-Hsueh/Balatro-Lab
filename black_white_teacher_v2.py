"""Public black/white teacher v2. Evaluate whole lineups, including cash and growth.
No run seed, engine reference, future offers or hidden cards enter this module.
"""
import math
from native_hand_preview import visible_scores
from black_white_round_v2 import select as round_move
from black_white_teacher import (PROBES, PLANET, R, ROLES, score, consumable, portfolio)

# A repeatable synthetic panel. Do not privilege a particular suit or held rank.
def probes():
    suits=('Clubs','Diamonds','Spades','Hearts');out=[]
    for s in (0,1):
        for typ,rr,m in PROBES:
            rr=[(r-2+5*s)%13+2 for r in rr] if typ not in ('Straight','Flush') else rr
            h=[dict(key='c_base',rank=R[r-2],suit=suits[(s if typ=='Flush' and i<5 else i+s)%4]) for i,r in enumerate(rr)]
            out.append((typ,h,m))
    return out
PROBE=probes()
MULT_END={'j_duo','j_trio','j_tribe','j_family','j_order','j_card_sharp','j_stencil','j_cavendish','j_acrobat','j_hologram','j_blackboard','j_ramen','j_constellation','j_madness','j_lucky_cat','j_vampire','j_drivers_license','j_baseball','j_campfire','j_steel_joker','j_throwback','j_seeing_double'}
ECON={'j_golden':3.6,'j_rocket':4.4,'j_mail':4.4,'j_cloud_9':4,'j_to_the_moon':3.5,'j_trading':3,'j_chaos':3.2,'j_business':2.8,'j_rebate':3,'j_reserved_parking':1.8,'j_gift':2.4,'j_gros_michel':1,'j_faceless':2,'j_riff_raff':4,'j_cartomancer':5,'j_vagabond':4}

COPY_PRIORITY={'j_triboulet':20,'j_ancient':18,'j_hologram':14,'j_cavendish':15,'j_hanging_chad':12,'j_photograph':13,'j_burglar':13,'j_constellation':12,'j_stuntman':12,'j_burnt':12,'j_card_sharp':13,'j_acrobat':10,'j_trousers':9,'j_flash':9,'j_abstract':8,'j_gros_michel':7,'j_half':8,'j_blue_joker':7,'j_mail':5,'j_fibonacci':8}
def sorted_line(line):
    copies=[j for j in line if j.get('key')=='j_blueprint'];brains=[j for j in line if j.get('key')=='j_brainstorm'];rest=[j for j in line if j.get('key') not in ('j_blueprint','j_brainstorm')];rest.sort(key=order)
    if not rest or not(copies or brains):return sorted(line,key=order)
    best=max(rest,key=lambda j:COPY_PRIORITY.get(j.get('key'),0)+2*max(0,j.get('x_mult',1)-1)+.1*j.get('mult',0));i=next(i for i,j in enumerate(rest) if j is best)
    if brains:return copies+[best]+rest[:i]+rest[i+1:]+brains
    return rest[:i]+copies+rest[i:]

def order(c):
    k=c.get('key');return 2 if k=='j_blueprint' else 3 if k in MULT_END else 1 if k=='j_brainstorm' else 0

def lineup(v,js,cash):
    """Value of current and near-future build. Units: log score plus income/options."""
    ante=v['ante_num'];life=min(1,(9-ante)/4);keys=[j.get('key') for j in js];parts=[]
    for j in js:
        c=dict(j);k=c.get('key');c['bonus']=c.get('chips',0)
        if k=='j_ice_cream':c['bonus']=max(0,c.get('chips',100)-25*life)
        if k in ('j_square','j_wee','j_runner','j_castle'):c['bonus']+=dict(j_square=22,j_wee=26,j_runner=35,j_castle=27)[k]*life
        if k in ('j_green_joker','j_trousers','j_flash','j_red_card','j_ride_the_bus'):c['mult']=c.get('mult',0)+{'j_trousers':12,'j_green_joker':5,'j_flash':9,'j_red_card':7,'j_ride_the_bus':3}[k]*life
        if k=='j_popcorn':c['mult']=max(0,c.get('mult',20)-7*life)
        if k in ('j_constellation','j_hologram','j_lucky_cat','j_vampire','j_campfire'):c['x_mult']=max(1,c.get('x_mult',1))+dict(j_constellation=.85,j_hologram=1.4,j_lucky_cat=.4,j_vampire=.55,j_campfire=.6)[k]*life
        parts.append(c)
    parts=sorted_line(parts);levels=v['hands'];board=v['board'];points=[]
    w=dict(deck=v['deck'],stake=1,ante=ante,round=v['round_num'],chips=0,blind=100000,current='bl_big',money=cash,discards=1,hands=2,draw_n=36,total_n=52,levels=levels,jokers=parts,joker_limit=board['joker_slots'],skips=board['skips'],played_hands={'Pair':1,'Two Pair':1},hands_played=1,base_hands=3,tarot_usage=sum(n for k,n in v['usage'].items() if k[2:] not in PLANET))
    for t,h,m in PROBE:
        w['hand']=h
        native=visible_scores(w,[m],3)
        pts=native[0][1] if native else score(w,m)[0];points.append(math.log(max(1,pts)))
    # Emphasize reasonably accessible scoring lines rather than arithmetic mean dominated by a rare high roll.
    typ=[(a+b)/2 for a,b in zip(points[:5],points[5:])];weights=[.30,.27,.20,.15,.08]
    value=.62*sum(p*w for p,w in zip(typ,weights))+.38*max(x+y for x,y in zip(typ,(-.2,-.15,-.35,-.5,-.75)))
    extra={'j_burglar':.87,'j_burnt':.67*life,'j_ancient':.9,'j_baseball':.38*sum(j.get('rarity')==2 for j in js),'j_seeing_double':.42,'j_madness':-1.6 if len(js)>1 else .55,'j_blueprint':.27,'j_brainstorm':.24,'j_troubadour':-.55,'j_stuntman':-.22,'j_fortune_teller':math.log1p((sum(v.get('usage',{}).values())*.6+3*life)/14),'j_chicot':.34,'j_mr_bones':.6 if ante>=7 else .24,'j_four_fingers':.35,'j_shortcut':.31,'j_smeared':.26,'j_drunkard':.20,'j_juggler':.19,'j_space':.18,'j_certificate':.25,'j_astronomer':.4,'j_erosion':.05,'j_marble':.18 if 'j_hologram' in keys else .04}
    premium={'j_flash':.70,'j_stuntman':.43,'j_trousers':.54,'j_supernova':.45,'j_card_sharp':.34,'j_ride_the_bus':.22,'j_burglar':.38,'j_mail':.24,'j_riff_raff':-.25,'j_red_card':-.38,'j_chaos':-.16,'j_popcorn':-.24,'j_ice_cream':-.18,'j_rocket':.32,'j_faceless':.24,'j_golden':.25,'j_constellation':.35,'j_blueprint':.45,'j_brainstorm':.27,'j_acrobat':.24}
    value+=sum(extra.get(k,0)+life*premium.get(k,0)+life*ECON.get(k,0)*(.17 if ante<5 else .080) for k in keys)
    if 'j_hanging_chad' in keys:value+=.12*life
    if 'j_photograph' in keys:value+=.32*life
    if 'j_madness' in keys and len(keys)>1:value-=1.5
    if 'j_blueprint' in keys and len(keys)==1:value-=.5
    if 'j_burnt' in keys:value+=.35*life
    if 'j_constellation' in keys or 'j_hologram' in keys:value+=.38*life
    if 'j_ramen' in keys:value-=.19*life
    return value

def planet(k,v):
    typ=PLANET.get(k[2:]);js={j.get('key') for j in v['jokers']};ante=v['ante_num']
    if not typ:return 0
    level=v['hands'].get(typ,{});played=level.get('played',0);lv=level.get('level',1)
    affinity={'Pair':4.8,'Two Pair':6.0,'Straight':7.3,'Flush':5.7,'Full House':5.3,'High Card':1.7}.get(typ,1)
    if typ=='Straight' and js & {'j_runner','j_order','j_shortcut','j_four_fingers'}:affinity+=5
    if typ=='Two Pair' and 'j_trousers' in js or typ=='Flush' and js & {'j_smeared','j_tribe'}:affinity+=4
    return affinity+min(4,played/max(1,ante))+.7*min(lv-1,4)+3*('j_constellation' in js)

def market(v,choices):
    js=v['jokers'];n=len(js);b=v['board'];a=v['ante_num'];cash=v['money'];room=b['joker_slots']-n;keys={j.get('key') for j in js};phase=v['state'];cache={}
    def value(line,money):
        k=(tuple(id(j) for j in line),money)
        if k not in cache:cache[k]=lineup(v,line,money)
        return cache[k]
    emergency=False
    if phase=='SHOP':
        boss=v['blinds']['Boss'].get('score') or (600,1600,4000,10000,22000,40000,70000,100000)[a-1]
        emergency=portfolio(v,js)<math.log(max(1,boss/3))+.06
    def price(d):return d*(.033 if a<7 else .015)+max(0,min(25,cash)-max(0,cash-d))*(.075 if a<6 and n>=2 and not emergency else .013)
    def gain(c,line,money):
        merit=value(line+[c],money-c.get('cost',0))-value(line,money)
        if emergency or n<2 and a<=2:merit+=1.45*(portfolio(v,line+[c])-portfolio(v,line))
        return merit
    def grade(act):
        op=act.op
        if op=='SkipPack':return .59 if 'j_red_card' in keys else 0
        if op in ('NextRound','SelectBlind','CashOut'):return 0
        if op=='SkipBlind':
            tag=v['blinds'][b['blind_on_deck']].get('tag');bonus='tag_double' in v['tags'];ok=(tag=='tag_investment' and a<=4 and cash<30) or (tag=='tag_economy' and cash>=22 and a<=6) or (tag in ('tag_holo','tag_foil','tag_buffoon') and a<=2 and n<2) or (tag=='tag_negative' and n>=4 and a<=7) or (tag=='tag_orbital' and v['blinds'][b['blind_on_deck']].get('orbital_hand') in ('Pair','Flush','Straight','Two Pair') and a>=3)
            if a==1 and b['blind_on_deck']=='Big' and not n:ok=False
            return 3 if ok else -1
        if op=='Reroll':
            fee=v['round']['reroll_cost'];reserve=25 if a<=5 else (16 if a==6 else 7 if a==7 else 0)
            if emergency and n<4 and cash>=fee+6:reserve=min(reserve,4)
            if a>=3 and cash>=fee+6:
                # A full bank has no value after busting. Probe scores excluding ancillary income credits.
                combat=value(js,cash)-sum(ECON.get(j.get('key'),0)*.075 for j in js)
                target=v['blinds']['Boss'].get('score') or 1
                if a>=5 and combat<math.log(max(1,target/3))-.8:reserve=min(reserve,13)
            return .035 if cash>=reserve+fee+5 or fee==0 else -.2
        if not act.targets:return -50
        z,i=act.targets[0];c=v[z][i];k=c.get('key','');cost=c.get('cost',0)
        if op=='SellCard' and z=='jokers':
            if phase=='SELECTING_HAND' and v['current'].get('key')=='bl_final_leaf' and not v['current'].get('disabled'):return 100+value(js[:i]+js[i+1:],cash)
            if phase in ('SHOP','PACK_OPENING') and room==0:
                stock=v['shop'] if phase=='SHOP' else v['pack'];line=js[:i]+js[i+1:];alts=[value(line+[other],cash+c.get('sell_cost',0)-other.get('cost',0))-value(js,cash)-price(other.get('cost',0)-c.get('sell_cost',0)) for other in stock if other.get('set')=='Joker' and other.get('cost',0)<=cash+c.get('sell_cost',0)]
                best=max(alts,default=-1)
                if best>.075:return 5+best
            return -50
        if op=='SwapJokersRight':
            wanted=sorted_line(js);pos={id(j):z for z,j in enumerate(wanted)}
            return 4 if pos[id(c)]>pos[id(js[i+1])] else -40
        if op=='RedeemVoucher' and k in ('v_grabber','v_nacho_tong','v_telescope','v_paint_brush') and n>=2:return 2.4-price(cost)
        if op=='RedeemVoucher':return {'v_grabber':1.5,'v_nacho_tong':1.5,'v_paint_brush':1,'v_wasteful':.65,'v_telescope':1.05,'v_clearance_sale':.92 if a<6 else .3,'v_overstock_norm':.9 if a<6 else .45,'v_seed_money':.85 if cash>=35 else .2}.get(k,0)-price(cost)
        if op=='OpenBooster':
            p=(1.0 if room else .64) if 'buffoon' in k else .46 if 'celestial' in k else .49 if 'arcana' in k else .65 if 'standard' in k and 'j_hologram' in keys else .34 if 'standard' in k else .43 if 'spectral' in k else 0
            if n<=2 and 'buffoon' in k:p+=.15
            if 'standard' in k and 'j_hologram' in keys:p+=1.3
            if 'celestial' in k and 'j_constellation' in keys:p+=.8
            if n>=4 and a>=4 and cash-cost>=12 and 'buffoon' in k and not keys & MULT_END:p+=.38
            if 'celestial' in k and (emergency or a>=3 or 'v_telescope' in v['redeemed']):p+=.45
            if 'arcana' in k and a>=5 and n>=4:p+=.28
            if 'standard' in k and not any(c.get('seal')=='Blue' for c in v['catalog']):p+=.08
            if 'arcana' in k and cash>=20:p+=.30
            if not room and 'buffoon' in k:p-=.23
            if 'jumbo' in k or 'mega' in k:p+=.08
            return p-price(cost)-(.27 if cash-cost<17 and 1<n and a<6 else 0)
        if op in ('BuyCard','PickPackCard','BuyAndUse','UseConsumable'):
            if c.get('set')=='Joker' and not room and c.get('edition')!='negative':return -40
            if c.get('set')=='Joker':return gain(c,js,cash)-price(cost)+(.15 if n<2 else 0)-.02
            if op=='BuyCard':
                if k in ('c_hermit','c_temperance') and cash-cost<10 and a<5 and len(v['consumables'])<2:return .25
                if k in ('c_justice','c_chariot','c_death','c_trance','c_cryptid') and cash-cost>=18 and not v['consumables']:return .26
                return -20
            if c.get('rank') or k.startswith('m_'):
                return 1.8*(c.get('seal')=='Blue')+1.1*(c.get('seal')=='Purple')+.7*(c.get('key') in ('m_steel','m_glass','m_lucky'))+.4*bool(c.get('edition'))+.65*('j_hologram' in keys)-.25
            points=planet(k,v) or consumable(k,v)
            special={'c_fool':planet(b.get('last_tarot_planet','') or '',v)+1 if b.get('last_tarot_planet') in ('c_mercury','c_uranus','c_saturn','c_jupiter') else 3,'c_hermit':min(20,max(0,cash-cost))*1.55,'c_temperance':min(50,sum(j.get('sell_cost',0) for j in js))*1.35,'c_black_hole':40,'c_soul':38 if room else 0,'c_immolate':22,'c_trance':26,'c_deja_vu':12,'c_aura':12,'c_cryptid':13,'c_ankh':0,'c_hex':23 if n==1 else 0,'c_wraith':17 if room and cash<12 else 0,'c_medium':18,'c_death':9,'c_hanged_man':9,'c_chariot':14,'c_justice':13,'c_magician':10,'c_empress':9}
            points=special.get(k,points)
            if k=='c_hermit' and op=='UseConsumable' and cash<16 and a<=5:return -2
            if 'j_hologram' in keys and k=='c_cryptid':points+=15
            if k=='c_fool' and b.get('last_tarot_planet') in ('c_hermit','c_temperance','c_trance','c_cryptid'):points+=15
            if k=='c_judgement' and not room:points=0
            if c.get('set')=='Planet' and ('j_constellation' in keys or emergency and planet(k,v)>7):points+=3
            if k=='c_temperance' and op=='UseConsumable' and points<6 and a<=4:return -2
            targets=[v['hand'][j] for zone,j in act.targets if zone=='hand'];quality=0
            if targets:
                def keep(card):return 2*(card.get('seal')=='Blue')+.8*bool(card.get('seal'))+1.3*(card.get('key') in ('m_glass','m_steel','m_lucky'))+.9*bool(card.get('edition'))+(.35 if card.get('rank') in ('King','Queen','Jack','Ace') else 0)
                quality=sum(keep(t) for t in targets)
                if k=='c_death':quality=(keep(targets[-1])-keep(targets[0]))*1.8 if len(targets)==2 else 0
                elif k=='c_hanged_man':quality=len(targets)-quality
                else:quality+=len(targets)*.45
            return .065*(points+quality)-price(cost)-(.17 if op=='BuyAndUse' and cash-cost<23 and a<6 else 0)+(.72 if op=='UseConsumable' and points else 0)-.01
        return -50
    return max(choices,key=grade),grade

def decide(v,choices):
    if v['state']=='SELECTING_HAND':
        extras=[a for a in choices if a.op=='UseConsumable' or (a.op=='SellCard' and v['current'].get('key')=='bl_final_leaf')]
        if extras:
            a,f=market(v,extras)
            if f(a)>0:return a
        return round_move(v,choices)
    return market(v,choices)[0]
