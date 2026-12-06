"""The same public-only tactical search for simulator and native action lists."""
from native_hand_preview import arguments
from native_market_preview import front
from balatro_round_preview import choose_tactic


def search_action(v,action,legal,budget):
    parts=action.split()
    if parts[0] not in ("discard","play"):return action
    args=arguments(v)
    if args is None or not v.get("deck_catalog"):return action
    pool=[]
    for c in v["deck_catalog"]:
        if c["unplayed"]:pool.extend([front(c)]*c["unplayed"])
    if len(pool)!=v["draw_n"]:return action
    play=[];discard=[]
    for s in legal:
        if s.startswith("play "):play.append(int(s.split()[1]))
        elif s.startswith("discard "):discard.append(int(s.split()[1]))
    if len(play)>12000 or len(discard)>12000:return action
    which,mask=choose_tactic(*args,sorted(pool),(parts[0]=="discard",int(parts[1])),
                             play,discard,*budget)
    result=f"{'discard' if which else 'play'} {mask}"
    assert result in legal
    return result
