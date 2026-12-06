"""Numeric projection of the native visible state for the isolated scoring model."""
from pathlib import Path
import math
import sys

from native_visible import E, H, J, R

sys.path.insert(0, str(Path(__file__).resolve().parent / ".runtime"))
from balatro_visible_preview import choose_kickers, score_masks


SUITS = ["Spades","Hearts","Clubs","Diamonds"]
EDITIONS = [None,"foil","holo","polychrome","negative"]
SEALS = [None,"Gold","Red","Blue","Purple"]


def arguments(v):
    hand = v["hand"] or []
    owned = v["jokers"] or []
    if not 0 < len(hand) <= 32 or not v.get("current"):
        return None
    if any(c.get("hidden") or c.get("unknown_face") for c in [*hand,*owned]):
        return None
    counts = v.get("played_hands") or {}
    levels = v.get("levels") or {}
    ht = []
    for name in H:
        h = levels.get(name)
        ht.append([h["level"],h["chips"],h["mult"],h.get("played",0),counts.get(name,0),1]
                  if h else [0.]*6)
    faces = []
    for card in hand:
        k = card.get("key")
        if k not in E or k != "m_stone" and (card.get("suit") not in SUITS or str(card.get("rank")) not in R):
            return None
        faces.append([SUITS.index(card["suit"]) if k!="m_stone" else 0,
                      R.index(str(card["rank"])) if k!="m_stone" else 0,E.index(k),
                      EDITIONS.index(card.get("edition")),SEALS.index(card.get("seal")),
                      bool(card.get("debuff")),card.get("perma_bonus",0),bool(card.get("forced")),
                      bool(card.get("played_this_ante"))])
    jokers = []
    for c in owned:
        if c.get("key") not in J:
            return None
        rank = R.index(str(c["rank"])) + 1 if str(c.get("rank")) in R else 0
        suit = SUITS.index(c["suit"]) + 1 if c.get("suit") in SUITS else 0
        jokers.append((c["key"],[EDITIONS.index(c.get("edition")),bool(c.get("debuff")),
                                bool(c.get("eternal")),c.get("sell_cost",0),
                                c.get("mult",math.nan),c.get("bonus",math.nan),c.get("x_mult",math.nan),
                                rank,suit,*[c.get(k,math.nan) for k in ("caino_xmult","loyalty_remaining",
                                "steel_tally","stone_tally","driver_tally","extra")],bool(c.get("rental"))]))
    public = [v["ante"],v["round"],v["money"],v["chips"],v["blind"],bool(v.get("disabled")),
              v["hands"],v["discards"],v.get("hands_played",0),v.get("discards_used",0),
              v.get("pchance",1),v["draw_n"],v["total_n"],v.get("skips",0),v["joker_limit"],
              v.get("tarot_usage",0),v.get("base_hands",4),v.get("base_discards",3),v.get("hand_limit",len(hand))]
    if public[11]+len(hand)>public[12]:
        return None
    return v["deck"],v["stake"],v["current"],public,faces,jokers,ht


def visible_scores(v,masks,samples=6):
    args=arguments(v)
    if args is None or not masks or len(masks)>12000:return None
    return score_masks(*args,masks,samples)


def kicker_choice(v,first,legal,budget):
    args=arguments(v)
    if args is None or not v.get("deck_catalog") or len(legal)>12000:return first
    pool=[]
    for c in v["deck_catalog"]:
        if not c["unplayed"]:continue
        row=[SUITS.index(c["suit"]) if c["key"]!="m_stone" else 0,
             R.index(str(c["rank"])) if c["key"]!="m_stone" else 0,E.index(c["key"]),
             EDITIONS.index(c.get("edition")),SEALS.index(c.get("seal")),c.get("perma_bonus",0)]
        pool.extend([row]*c["unplayed"])
    if len(pool)!=v["draw_n"]:return first
    pool.sort()
    return choose_kickers(*args,pool,first,legal,*budget)
