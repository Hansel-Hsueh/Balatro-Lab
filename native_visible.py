"""Partial public-only encoder. No game, filesystem, model or simulator calls.
Single-state shapes for antezero_agent.model.obs_from_numpy. Never use this
approximation as evidence about a policy evaluated with Rust previews.
"""
import math
import operator
import re
import numpy as np


def _keys(prefix, words):
    return [prefix + w for w in words.split()]


J = _keys('j_', '''joker greedy_joker lusty_joker wrathful_joker gluttenous_joker jolly zany mad crazy droll sly wily clever devious crafty half stencil four_fingers mime credit_card ceremonial banner mystic_summit marble loyalty_card 8_ball misprint dusk raised_fist chaos fibonacci steel_joker scary_face abstract delayed_grat hack pareidolia gros_michel even_steven odd_todd scholar business supernova ride_the_bus space egg burglar blackboard runner ice_cream dna splash blue_joker sixth_sense constellation hiker faceless green_joker superposition todo_list cavendish card_sharp red_card madness square seance riff_raff vampire shortcut hologram vagabond baron cloud_9 rocket obelisk midas_mask luchador photograph gift turtle_bean erosion reserved_parking mail to_the_moon hallucination fortune_teller juggler drunkard stone golden lucky_cat baseball bull diet_cola trading flash popcorn trousers ancient ramen walkie_talkie selzer castle smiley campfire ticket mr_bones acrobat sock_and_buskin swashbuckler troubadour certificate smeared throwback hanging_chad rough_gem bloodstone arrowhead onyx_agate glass ring_master flower_pot blueprint wee merry_andy oops idol seeing_double matador hit_the_road duo trio family order tribe stuntman invisible brainstorm satellite shoot_the_moon drivers_license cartomancer astronomer burnt bootstraps caino triboulet yorick chicot perkeo''')
C = _keys('c_', '''fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune strength hanged_man death temperance devil tower star moon sun judgement world mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris familiar grim incantation talisman aura wraith sigil ouija ectoplasm immolate ankh deja_vu hex trance medium cryptid soul black_hole''')
V = _keys('v_', '''overstock_norm overstock_plus clearance_sale liquidation hone glow_up reroll_surplus reroll_glut crystal_ball omen_globe telescope observatory grabber nacho_tong wasteful recyclomancy tarot_merchant tarot_tycoon planet_merchant planet_tycoon seed_money money_tree blank antimatter magic_trick illusion hieroglyph petroglyph directors_cut retcon paint_brush palette''')
P = [f'p_{family}_{size}_{i+1}' for family in ('arcana','celestial','standard','buffoon','spectral') for size,n in [('normal',4),('jumbo',2),('mega',2)] for i in range(n if family not in ('buffoon','spectral') else n//2)]
T = _keys('tag_', 'uncommon rare negative foil holo polychrome investment voucher boss standard charm meteor buffoon handy garbage ethereal coupon double juggle d_six top_up skip orbital economy')
B = _keys('bl_', 'arm big club eye final_acorn final_bell final_heart final_leaf final_vessel fish flint goad head hook house manacle mark mouth needle ox pillar plant psychic serpent small tooth wall water wheel window')
H = 'Flush Five|Flush House|Five of a Kind|Straight Flush|Four of a Kind|Full House|Flush|Straight|Three of a Kind|Two Pair|Pair|High Card'.split('|')
CENTER = {k:i for i,k in enumerate(J+C+V+P+T+B+H,2)}
assert len(CENTER)==332 and CENTER['High Card']==333
E = ['c_base'] + _keys('m_', 'bonus mult wild glass steel stone gold lucky')
R = '2 3 4 5 6 7 8 9 10 Jack Queen King Ace'.split()
AREAS = 'hand jokers consumables shop vouchers boosters pack'.split()
PHASE = dict(BLIND_SELECT=0,SELECTING_HAND=1,SHOP=2,ROUND_EVAL=4,GAME_OVER=5,
             **dict.fromkeys('TAROT_PACK PLANET_PACK STANDARD_PACK BUFFOON_PACK SPECTRAL_PACK'.split(),3))
KINDS = 'select skip reroll_boss play discard use sell_joker sell_consumable buy buy_use redeem open reroll end_shop cash_out pick skip_pack'.split()
SUBJECT = {5:2,6:1,7:2,8:3,9:3,10:4,11:5,15:6}  # zero-based area
MASKED = {3,4,5,9,15}
PHASE_KINDS = ({0,1,2},{3,4},{8,9,10,11,12,13},{15,16},{14},set())
MISSING = ('no deck/discard composition or pile tokens; no PlayTop, score/build/order previews',
           'no reorders/sorts; hidden subjects restrict legal actions',
           'partial card counters, Joker targets, prices, blind thresholds/rewards, hand and run history; absent columns zero')


def _check(test, message):
    if not test:
        raise ValueError(message)


def _array(v,k):
    a=v.get(k,[])
    if isinstance(a,dict) and not a: return []  # empty Lua table via JSON
    _check(isinstance(a,(list,tuple)),k)
    return a


def _sl(x): return math.copysign(math.log1p(abs(x)),x)


def _phase(v):
    _check(v.get('schema')==1 and v['deck']=='b_plasma' and v['stake'] in range(4,9),'unsupported view')
    return 5 if v.get('terminal') in ('won','lost') else PHASE[v['state']]


def _rows(v):
    ph=_phase(v); areas=[_array(v,k) for k in AREAS]; nh=len(areas[0]); _check(nh<=32,'hand exceeds pointer space')
    hidden=any(c.get('hidden') for a in areas for c in a)
    groups={}
    for code in _array(v,'legal'):
        _check(isinstance(code,str) and re.fullmatch(r'[a-z_]+(?: (?:0|[1-9][0-9]{0,9})){0,2}',code),'invalid code')
        word,*args=code.split(); k=KINDS.index(word)
        _check(ph!=5 and (k in PHASE_KINDS[ph] or k in (5,6,7)), 'phase mismatch')
        if hidden and k not in (0,1,3,4,13,14,16): continue
        _check(len(args)==int(k in SUBJECT)+int(k in MASKED),'code arity')
        slot=int(args[0]) if k in SUBJECT else 0
        target=-1
        if k in SUBJECT:
            z=SUBJECT[k]; _check(slot<len(areas[z]),'slot out of area');target=sum(map(len,areas[:z]))+slot
        m=int(args[-1]) if k in MASKED else 0
        _check(m < (1<<nh) and m.bit_count()<=5 and (k not in (3,4) or m),'bad mask')
        groups.setdefault((k,target,slot),{})[m]=code
    rows=[]; maps=[]
    def add(k,t,s,lo,hi,a,r,lookup):
        signed=lambda x: x if x<2**31 else x-2**32
        rows.append((k,t,lo,hi,signed(a),signed(r),0,s));maps.append(lookup)
        _check(len(rows)<=96,'exact action space exceeds MAX_OPS')
    for (k,t,s),ms in groups.items():
        a=0;r=next(iter(ms));sizes=[]
        for m in ms: a|=m;r&=m;sizes.append(m.bit_count())
        lo,hi=min(sizes),max(sizes); free=(a^r).bit_count(); mandatory=r.bit_count()
        # Every member meets this envelope. Cardinality equality proves the converse.
        count=sum(math.comb(free,n-mandatory) for n in range(lo,hi+1))
        if count==len(ms): add(k,t,s,lo,hi,a,r,ms)
        else:
            for m,code in ms.items(): add(k,t,s,m.bit_count(),m.bit_count(),m,m,{m:code})
    _check(rows or ph==5,'no supported public action')
    return rows,maps


def native_action(view,flat_op,cmask=0,dest=0):
    """Resolve against this exact quiet view. Caller must recheck freshness before act."""
    _,maps=_rows(view); i,m,d=map(operator.index,(flat_op,cmask,dest))
    if -(1<<31)<=m<0: m+=1<<32
    _check(d==0 and 0<=i<len(maps) and m in maps[i],'not a listed legal selection')
    return maps[i][m]


def native_obs(view):
    v=view;ph=_phase(v); rows,_=_rows(v)
    ti=np.zeros((200,9),np.int32);tf=np.zeros((200,30),np.float32)
    gi=np.zeros(10,np.int32);gf=np.zeros(216,np.float32);ops=np.zeros((96,8),np.int32)
    n=0
    def token(z,s,key):
        nonlocal n
        _check(n<200,'public layout exceeds token limit');i=n;n+=1
        ti[i,[0,1,7]]=(z,key,s);return i
    for z,area in enumerate(AREAS,1):
        for s,c in enumerate(_array(v,area)):
            if c.get('hidden') or c.get('unknown_face'):
                it=token(z,s,334);tf[it,1]=1;tf[it,2]=c.get('cost',0)/10;continue
            k=c['key'];playing=k in E
            i=token(z,s,1 if playing else CENTER[k]);f=tf[i]
            if playing:
                ti[i,4]=E.index(k)
                if k!='m_stone':
                    ti[i,2]='Spades Hearts Clubs Diamonds'.split().index(c['suit'])+1
                    ti[i,3]=R.index(str(c['rank']))+2
                f[23]=1 if k=='m_glass' else 0
            elif k in ('j_idol','j_mail','j_ancient','j_castle'):
                if c.get('suit'): ti[i,2]='Spades Hearts Clubs Diamonds'.split().index(c['suit'])+1
                if c.get('rank'): ti[i,3]=R.index(str(c['rank']))+2
            if c.get('edition'): ti[i,5]='foil holo polychrome negative'.split().index(c['edition'])+1
            if c.get('seal'): ti[i,6]='Gold Red Blue Purple'.split().index(c['seal'])+1
            f[0]=c.get('debuff',0);f[2]=c.get('cost',0)/10;f[3]=c.get('sell_cost',0)/10
            f[5]=_sl(c.get('x_mult',1)-1)
            f[4]=_sl(c.get('mult',0));f[6]=_sl(c.get('bonus',0));f[9]=_sl(c.get('perma_bonus',0))
            f[15:20]=(c.get('eternal',0),c.get('perishable',0),c.get('tally',0)/5,c.get('rental',0),c.get('forced',0))
    for s,k in enumerate(_array(v,'tags')): token(8,s,CENTER[k])
    gi[:3]=(ph,v['stake'],13)
    if v.get('current'): gi[3]=1+B.index(v['current'])
    for s,b in enumerate(_array(v,'blinds')):
        _check(s<3,'extra blind');k=b['key'];i=token(9,s,CENTER[k]);bid=1+B.index(k)
        if s==2: gi[4]=bid
        if b.get('tag') and s<2: gi[5+s]=ti[i,8]=1+T.index(b['tag'])
        if b.get('status') in ('Select','Upcoming','Current','Defeated','Skipped'):
            tf[i,2+('Select','Upcoming','Current','Defeated','Skipped').index(b['status'])]=1
        tf[i,7]=b.get('on_deck',False)
    for s,k in enumerate(H):
        i=token(10,s,CENTER[k]);levels=v.get('levels') or {}
        if k in levels:
            h=levels[k];tf[i,:4]=(h['level']/10,_sl(h['chips']),_sl(h['mult']),_sl(h['played']));tf[i,5]=1
    for i,k,scale in [(0,'ante',8),(1,'round',24),(5,'hands',5),(6,'discards',5),(7,'money',25),
                      (9,'hand_limit',10),(10,'joker_limit',5),(12,'cons_limit',2),(14,'reroll_cost',5),
                      (17,'skips',5),(18,'draw_n',52),(20,'total_n',52),(21,'hands_played',4),
                      (22,'discards_used',4),(23,'choices',1),(28,'disabled',1),(29,'boss',1)]:
        if k in v: gf[i]=v[k]/scale
    gf[11]=len(_array(v,'jokers'))/5;gf[13]=len(_array(v,'consumables'))/2
    gf[2:4]=(_sl(v.get('blind',0)),_sl(v['chips']))
    if 'blind' in v: gf[4]=min(4,v['chips']/max(1,v['blind']))
    gf[8]=_sl(v['money']);gf[25]=v.get('terminal')=='won'
    for k in v.get('used',{}): gf[48+V.index(k)]=1
    hand=_array(v,'hand');hidden=sum(bool(c.get('hidden')) for c in hand)
    gf[154]=hidden/8
    if 'draw_n' in v: gf[151]=(v['draw_n']+hidden)/52
    if rows: ops[:len(rows)]=rows
    _check(np.isfinite(tf).all() and np.isfinite(gf).all(),'nonfinite observation')
    return dict(tok_i=ti,tok_f=tf,glob_i=gi,glob_f=gf,ops=ops,ops_f=np.zeros((96,7),np.float32),
                n_hand=np.int32(len(hand)),n_tokens=np.int32(n),n_ops=np.int32(len(rows)),partial=np.bool_(True))
