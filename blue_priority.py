"""Complete every exact Blue Stake win before Purple, then allow higher stakes."""
DECKS = tuple("b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_plasma b_erratic".split())


def active_stake(progress):
    return 5 if any(not progress.get(deck, {}).get(5, 0) for deck in DECKS) else 6


def pending(progress, stake=None):
    if stake is None:
        stake = active_stake(progress)
    return {deck for deck in DECKS if not progress.get(deck, {}).get(stake, 0)}


def permitted(progress, deck, stake):
    missing = pending(progress)
    return not missing or (deck in missing and stake <= active_stake(progress))
