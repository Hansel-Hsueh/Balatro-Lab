"""Reproduce the pretrained policy's hand shortlist from the native public view."""
from native_hand_preview import arguments
from balatro_candidate_preview import policy_candidates


def training_shortlist(view, legal, count=8):
    args = arguments(view)
    if args is None or count <= 0:
        return None
    rows = policy_candidates(*args, min(count, 8))
    if not rows or not all(mask in legal for mask, *_ in rows):
        return None
    return rows
