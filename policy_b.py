"""Phase B. Rollout-local memory of previously observed points and purchase thresholds."""
import math,statistics
from collections import Counter
import numpy as np
from agent import blind,nominal,rank
from plasma_policy import (FEATURES as A_FEATURES, D as A_D, options as original,scale,card_val,
                          joker_val,ECON,SCALING,XM,MULT,SEQS,HANDS,BASE)
FEATURES=A_FEATURES+("danger_search","panic_pack","target_chips","interest_guard","blue_seal","planet_focus")
D=len(FEATURES)
HANDY={'j_stuntman':8.5,'j_bull':9.,'j_blue_joker':4.,'j_banner':4.8,
       'j_odd_todd':3.8,'j_scary_face':4.1,'j_arrowhead':4.,'j_clever':3.4,'j_sly':2.9,'j_devious':2.7,'j_crafty':3.4,'j_wily':2.5,
       'j_ice_cream':3.6,'j_wee':3.9,'j_runner':4.6,'j_square':2.2,'j_hanging_chad':4.7,'j_foil':2.}
BETTER_ECON={'j_mail','j_rocket','j_to_the_moon','j_golden','j_cloud_9','j_trading','j_riff_raff','j_chaos'}
class Policy:
    def __init__(self):
        self.prev=None;self.round_scores={};self.besthand={};self.skip_history=set()
    def ingest(self,v):
        pv=self.prev
        if pv and pv['state']=='SELECTING_HAND' and pv['round_num']==v['round_num']:
            d=v['round']['chips']-pv['round']['chips']
            if d>0:
                self.round_scores.setdefault(pv['round_num'],[]).append(d)
                for k,hh in v['hands'].items():
                    if hh['played']>pv['hands'][k]['played']:
                        self.besthand[k]=.65*self.besthand.get(k,d)+.35*d
        self.prev=v
    def __call__(self,v,z):
        self.ingest(v);ops=original(v,z);st=v['state']
        if st not in ('SHOP','SMODS_BOOSTER_OPENED','PACK_OPENING','SELECTING_HAND'):return ops
        cash=v['money'];a=v['ante_num'];j=v['jokers'];keys={c['key'] for c in j if not c['hidden']};nj=len(j);bull='j_bull' in keys
        if st=='SELECTING_HAND':
            # Build small combinatorial draws based on a traditional unknown deck, not actual future draws.
            # Prefer draws that could reach multiple straights or a 4-flush, accounting for public levels.
            h=v['hand'];r=v['round'];b=blind(v);target=b.get('score') or 1
            plays=[x for x in ops if x[1]=='play'];top=max((s for s,_,_ in plays),default=0)
            force=next((i for i,c in enumerate(h) if c['selected']),None)
            if r['discards_left'] and len(h)>=5:
                groups={}
                for i,c in enumerate(h):
                    if rank(c):groups.setdefault(rank(c),[]).append(i)
                cand={}
                def propose(keep,worth):
                    throw=sorted(set(range(len(h)))-set(keep),key=lambda i:(h[i].get('seal')=='BLUE',h[i]['enh'] in ('GOLD','STEEL'),nominal(h[i]),i))[:5]
                    if force is not None and force not in throw:throw=([force]+throw)[:5]
                    if throw:
                        k=tuple(sorted(throw));cand[k]=max(cand.get(k,-100.),worth)
                for typ,group in [('Flush',by) for by in [[i for i,c in enumerate(h) if c['suit']==s and not c['hidden']] for s in ('S','C','H','D')]]:
                    if len(group) not in (3,4):continue
                    has=len(group);hand=v['hands'][typ];p=(.13 if has==3 else .62)
                    if 'j_four_fingers' in keys:p+=.27
                    pot=2*math.log1p((hand['chips']+hand['mult']+38)/45)+.5*('j_crafty' in keys)
                    propose(group,p*pot+.18*z[12])
                pats={}
                for seq in SEQS:
                    have=tuple(sorted(set(seq)&groups.keys()))
                    if len(have) not in (3,4):continue
                    pats.setdefault(have,0);pats[have]+=1
                for rr,nse in pats.items():
                    hand=v['hands']['Straight'];n=len(rr)
                    p=(.09 if n==3 else .34)*min(nse,2)
                    if 'j_shortcut' in keys or 'j_four_fingers' in keys:p+=.27
                    pot=2*math.log1p((hand['chips']+hand['mult']+38)/44)+.75*('j_runner' in keys)
                    propose([max(groups[q],key=lambda i:nominal(h[i])) for q in rr],p*pot+.18*z[11])
                if cand and top<2.78:
                    take=max(cand,key=cand.get);quality=cand[take];criterion=-.80+.85*quality+.22*z[10]+.30*(r['hands_left']<=2)
                    if top<criterion:ops=[(max(top+.45,2.55),'discard',{'cards':list(take)})]+[u for u in ops if u[1]!='discard']
                # Burnt Joker upgrades first discarded hand EACH blind. Especially reliable for pairs.
                if 'j_burnt' in keys and r['discards_left']>=3:
                    priority=sorted(plays,key=lambda e:e[0],reverse=True)
                    if priority:ops.append((5.15,'discard',priority[0][2]))
            return sorted(ops,key=lambda e:-e[0])
        recent=[max(vs) for _,vs in sorted(self.round_scores.items())[-3:]]
        capacity=statistics.median(recent) if recent else 950
        upcoming=next((b for k in ('small','big','boss') if (b:=v['blinds'].get(k,{})).get('status') in ('SELECT','UPCOMING')),None)
        target=upcoming.get('score') if upcoming else None
        if not target:target=next((b.get('score') for b in v['blinds'].values() if b.get('type')=='BOSS'),3000)
        threat=min(3,max(0,math.log2(max(1,target)/max(1,capacity*2.6))+.55+.22*z[16]))
        if nj==0:threat=max(threat,.9)
        reserve=max(2,min(38,21+4.5*z[0]+3*z[19] - 6*threat - 4*(a>=6) - 9*(a>=8)))
        if bull:reserve=max(reserve,min(110,38+cash*.48))
        excess=cash-reserve;stretched=.7*max(0.,(17-cash)/17)
        out=[]
        def adjust(c,where):
            k=c['key'];jk=c['kind']=='JOKER';panic=threat
            if jk:
                x=(.50+.12*z[18])*HANDY.get(k,0)*(1+panic*.48)
                if k=='j_bull':x+=2+min(9,cash/12)
                if k in ('j_blueprint','j_brainstorm'):x+=5
                if k=='j_runner':x+=1.6
                if k in ('j_certificate','j_burnt'):x+=3.8
                if k=='j_burglar':x+=2.6
                if k=='j_ancient':x+=1.9
                if k=='j_photograph':x+=2.5+5*('j_hanging_chad' in keys)
                if k=='j_hanging_chad':x+=5*('j_photograph' in keys)
                if k in BETTER_ECON and not keys&HANDY.keys() and a<=3:x-=1.7
                if k in BETTER_ECON and cash>45 and not bull:x-=2.
                if k in MULT and keys&XM.keys():x+=1.7
                if k in XM and nj>=2 and keys&MULT.keys():x+=1.
                if c['eternal'] and nj>=2 and c['edition']!='NEGATIVE' and k not in HANDY and k not in ('j_blueprint','j_brainstorm'):x-=2
                return x
            if c['kind']=='PLANET':
                hands={'c_saturn':'Straight','c_uranus':'Two Pair','c_jupiter':'Flush','c_earth':'Full House','c_mercury':'Pair','c_pluto':'High Card','c_venus':'Three of a Kind'}
                typ=hands.get(k)
                if not typ:return -.9
                h=v['hands'][typ];lev=max(0,h['chips']-BASE[HANDS.index(typ)][0]);fit=((1.2 if typ in ('Straight','Flush','Two Pair') else .6)+.17*math.log1p(h['played'])+.45*math.log1p(lev/20))
                return (.75+.15*z[21])*fit+.24*threat
            if c.get('seal')=='BLUE' and c['kind'] in ('DEFAULT','ENHANCED'):return 5+.55*z[20]
            if k in ('c_hermit','c_temperance'):return 1.4
            if k in ('v_grabber','v_nacho_tong','v_overstock_norm','v_telescope','v_overstock_plus'):return 2.8
            return 0
        for u,m,p in ops:
            if m=='reroll':
                rc=v['round']['reroll_cost']
                u=(.9+.45*z[2]+.60*math.log1p(max(0,excess))+.95*threat
                   -.42*max(0,rc-5)-1.1*(excess<rc+1)-2.3*(excess<1)-.9*bull)
            elif m=='buy':
                area= 'packs' if 'pack' in p else 'vouchers' if 'voucher' in p else 'shop';idx=next(iter(p.values()));c=v[area][idx];k=c['key']
                if area=='packs':
                    if 'buffoon' in k:u+=2.1*(nj<nv(v))+1.6*threat*(nj<nv(v))+.44*z[17] -2.8*(nj>=nv(v))
                    elif 'celestial' in k:u+=1.0+.23*a
                    elif 'standard' in k:u+=.3+1.6*('j_hologram' in keys)
                    elif 'arcana' in k:u+=.4+.50*(cash>=20)
                else:u+=adjust(c,area)
                u+=.45*(cash>reserve+7)+.23*threat - stretched*(c['kind'] not in ('JOKER','BOOSTER'))
            elif m=='pack' and 'card' in p:u+=adjust(v['pack'][p['card']],'opened')
            out.append((u,m,p))
        # Do not let the old reserve hard-mask searching with $20 while dying.
        if st=='SHOP' and not any(x[1]=='reroll' for x in out):
            rc=v['round']['reroll_cost']
            if cash>=rc+3 and (cash>=reserve+rc or threat>=1.5 and not bull):
                out.append((.25+.40*threat+.3*z[2]-.53*max(0,rc-5)-.9*(excess<2),'reroll',{}))
        # Clear non-eternal weak slots for an affordable, substantial upgrade. No thoughtless sale.
        if st=='SHOP' and nj>=nv(v):
            std=[(joker_val(c,v,z,keys-{c['key']})+adjust(c,'own'),i) for i,c in enumerate(j) if not c['eternal'] and not c['hidden'] and c['edition']!='NEGATIVE']
            if std:
                weak,idx=min(std)
                for c in v['shop']:
                    if c['kind']=='JOKER' and c['buy']<=cash+j[idx]['sell']:
                        gain=joker_val(c,v,z,keys)+adjust(c,'shop')-weak-1.6*.8**threat
                        if gain>1:out.append((max(.8,gain),'sell',{'joker':idx}))
                if weak<1.6 and any('buffoon' in p['key'] and p['buy']<=cash for p in v['packs']):out.append((1.9,'sell',{'joker':idx}))
        return sorted(out,key=lambda x:-x[0])
def nv(v):return v['jokers_limit']
