"""Evidence for an observable legal alternative to a last play. Never made available to a policy."""
def pre_count(d,key):
 return sum(v==key for k,v in d.items() if k.startswith(('jokers.','joker.')) and k.endswith('.key'))

def disabled_proof(g,code):
 p=code.split()
 if len(p)!=2 or p[0]!='sell_joker' or g.phase!='round' or g.ante!=8:return None
 before=g.canonical();slot=int(p[1]);j=next((before.get(f'{prefix}.{slot}.key') for prefix in ('jokers','joker') if before.get(f'{prefix}.{slot}.key')),None)
 if j!='j_luchador' or before.get('blind.name')!='Violet Vessel':return None
 if before.get('blind.disabled')!='false':return None
 a0=g.ante;target=g.blind_chips;score=g.chips;blinds=g.blinds_cleared
 g.step(code);d=g.canonical()
 if not(g.is_terminal() and g.run_won and g.phase=='round_eval' and g.ante>a0 and d.get('blind_states.Boss')=='Defeated' and g.blinds_cleared==blinds+1 and g.chips==score and target>0 and score<target and score>=target/3):return None
 # The end-of-round cleanup clears the active blind. Its legal, effective in-action
 # target is fixed by Blind:disable (FinalVessel /= 3), not that post-cleanup zero.
 if g.blind_chips!=0 or pre_count(before,'j_luchador')!=pre_count(d,'j_luchador')+1:return None
 return dict(action=code,card=j,blind='Violet Vessel',target_before=target,target_after=target/3,cleared_blind_chips=g.blind_chips,score_after=g.chips,
             captured_native_transition=True,after_ante=g.ante,phase='round_eval')
