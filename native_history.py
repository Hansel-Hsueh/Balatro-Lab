"""Encode public round history, shop discounts and displayed joker counters."""
import math
import numpy as np
from native_visible import B, CENTER, H


def fill(view, obs):
    gi, gf = obs["glob_i"], obs["glob_f"]
    if view.get("faced_blind") in B:
        gi[3] = 1+B.index(view["faced_blind"])
    if view.get("last_poker_hand") in H:
        gi[7] = 1+H.index(view["last_poker_hand"])
    for field, i in [("last_tarot_planet",8),("shown_voucher",9)]:
        if view.get(field) in CENTER:
            gi[i] = CENTER[view[field]]
    fields = [
        ("current_reroll_price",14,5),("free_rerolls",15,1),("cashout",24,10),
        ("discount_percent",32,50),("run_unused_discards",34,20),("run_hands_played",35,50),
        ("ecto_hand_cost",39,3),("banana_extinct",42,1),("visible_pack_size",43,5),
        ("tarot_usage",44,10),("planet_usage",45,10),("spectral_usage",46,5),
    ]
    for key, i, scale in fields:
        if key in view:
            gf[i] = view[key]/scale
    if "deck_catalog" in view:
        gf[152] = sum(c["unplayed"] for c in view["deck_catalog"] if c["key"]=="m_stone")/10
    zones = obs["tok_i"][:int(obs["n_tokens"]),0]
    for pos, card in zip(np.flatnonzero(zones==2), view.get("jokers") or []):
        if card.get("hidden") or card.get("unknown_face"):
            continue
        y = obs["tok_f"][pos]
        if card.get("named_hand") in H:
            obs["tok_i"][pos,8] = 1+H.index(card["named_hand"])
        if "extra" in card: y[10] = card["extra"]/10
        if "caino_xmult" in card: y[13] = math.log1p(max(0,card["caino_xmult"]))
        if "loyalty_remaining" in card: y[14] = card["loyalty_remaining"]/5
        y[24] = sum(card.get(k,0) for k in ("steel_tally","stone_tally","driver_tally","nine_tally"))/10
    return obs
