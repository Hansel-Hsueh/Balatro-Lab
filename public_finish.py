"""Compare plays that can each finish the current blind, using public observations."""
from native_hand_preview import arguments
from balatro_finish_preview import choose_finish


PAYOFF_JOKERS = set("""j_wee j_square j_runner j_trousers j_ride_the_bus j_hiker
j_lucky_cat j_vampire j_business j_reserved_parking j_midas_mask j_ticket j_8_ball
j_sixth_sense j_seance j_superposition j_rough_gem""".split())


def choose(v, current, legal, free_slots):
    if v.get("current") in {"bl_hook", "bl_pillar", "bl_amber_acorn"}:
        return current
    hand = v.get("hand") or []
    active = {c.get("key") for c in v.get("jokers") or [] if not c.get("debuff")}
    if not active.intersection(PAYOFF_JOKERS) and not any(
            (c.get("seal") in {"Blue", "Gold"} or c.get("key") == "m_gold") and not c.get("debuff")
            for c in hand):
        return current
    args = arguments(v)
    if args is None or not 1 <= len(legal) <= 12000 or not 0 <= free_slots <= 80:
        return current
    return choose_finish(*args, free_slots, current, legal)
