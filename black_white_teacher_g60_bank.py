"""BW60 development 01: price speculative purchases in foregone future interest.
No episode state. Only projected UI fields and existing public actions are inputs.
"""
import black_white_teacher_v2 as v2


def yield_after(cash, board, rounds):
    """No-spend counterfactual; a modest fixed $4 payout replaces unknown future rewards."""
    income = 0
    for _ in range(rounds):
        rate = board.get('interest_amount', 1)
        interest = min(max(0, cash)//5, board.get('interest_cap', 25)//5) * rate
        income += interest
        cash += 4 + interest
    return income


def decide(v, choices):
    if v['state'] != 'SHOP':
        return v2.decide(v, choices)
    first, base = v2.market(v, choices)
    cash, b, a = v['money'], v['board'], v['ante_num']
    horizon = min(4, (8-a)*2)
    if horizon <= 0 or cash <= 0:
        return first
    owned = {j.get('key') for j in v['jokers']}
    # Charge primarily for optional lottery tickets. Do not block a first scorer.
    def grade(act):
        q = base(act)
        if act.op == 'Reroll':
            cost = v['round']['reroll_cost']; weight = .26 if len(owned)>=2 else .05
        elif act.targets and act.op in ('BuyAndUse','BuyCard','OpenBooster','RedeemVoucher'):
            z,i=act.targets[0]; card=v[z][i]; cost=card.get('cost',0); k=card.get('key','')
            if k in ('c_hermit','c_temperance','v_grabber','v_nacho_tong'):return q
            if card.get('set')=='Joker':weight=.035 if len(owned)<2 or k in v2.ECON else .11
            elif 'buffoon' in k and len(owned)<2:weight=.045
            elif 'standard' in k and 'j_hologram' in owned or card.get('set')=='Planet' and 'j_constellation' in owned:weight=.06
            else:weight=.25
        else:return q
        lost = yield_after(cash,b,horizon)-yield_after(cash-cost,b,horizon)
        return q - weight*lost
    return max(choices,key=grade)
