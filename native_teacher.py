"""Apply the qualified shop adviser to a face-up native shop action."""
import numpy as np
from achievement_native import encode_view
from copy_play import One,arr
from market_assess import set_advisor


class NativeTeacher:
    def __init__(self,model):
        if "adaptive_market" in model:
            from successor_market_fit import StageAdvisor
            self.adviser=StageAdvisor(model)
        elif "shop_pairs" in model:
            from gold_shop_pairs import Pairs
            self.adviser=Pairs(model)
        else:self.adviser=set_advisor(model)

    def act(self,v,action,reason):
        if v["state"]!="SHOP" or action.startswith("move_joker "):
            return action,reason
        legal=[s for s in arr(v,"legal") if not s.startswith("move_joker ")]
        obs,maps=encode_view(v,legal)
        candidates=[j for j,m in enumerate(maps) if action in m.values()]
        if len(candidates)!=1:return action,reason
        j=candidates[0];ops=np.array([j]);cards=np.zeros(1,np.uint32);dest=np.zeros(1,int)
        self.adviser.apply(One(obs),np.ones(1,bool),ops,cards,dest,v["deck"],v["stake"])
        if ops[0]==j:return action,reason
        pick=maps[ops[0]].get(0)
        assert pick in legal
        return pick,"learned_shop_choice"
