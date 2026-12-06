"""Jackdaw 1.2.0 sets gs.won before it checks game_over in end_round_body().
Use the completed final-blind transition, not raw won, for both return and success.
"""
def final_proof(prev,method,post):
    oldboss=next((b for b in prev["blinds"].values() if b.get("type")=="BOSS" and b.get("status")=="CURRENT"),{})
    newboss=next((b for b in post["blinds"].values() if b.get("type")=="BOSS"),{})
    score=post["round"]["chips"];target=oldboss.get("score")
    bones_before=sum(j.get("key")=="j_mr_bones" for j in prev.get("jokers",[]))
    bones_after=sum(j.get("key")=="j_mr_bones" for j in post.get("jokers",[]))
    saved=bool(target and score>=.25*target and bones_before>bones_after)
    gate=(method=="play" and prev["state"]=="SELECTING_HAND" and prev["ante_num"]==8 and
          oldboss and post["state"]=="ROUND_EVAL" and bool(post["won"]) and
          newboss.get("status")=="DEFEATED" and post["ante_num"]>prev["ante_num"] and target and
          (score>=target or saved))
    return {"clear":bool(gate),"before_ante":prev["ante_num"],"blind":oldboss.get("name"),"target":target,
            "after_ante":post["ante_num"],"state":post["state"],"boss_status":newboss.get("status"),
            "score":score,"raw_won":bool(post["won"]),"mr_bones":saved}

def true_win(prev,method,post):
    return bool(post["won"] and final_proof(prev,method,post)["clear"])
