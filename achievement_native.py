"""Public native observation adapter for the all-deck policy and ordinary game actions."""
import math
import numpy as np

from az_campaign import Actor
from copy_play import One, augment, arr, template
from copy_score import score
from ladder_finetune import deploy
from native_visible import native_obs, _rows


DECK_ID = {k: i for i, k in enumerate(
    "b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_plasma b_erratic".split())}


def encode_view(v, legal):
    assert v["schema"] == 1 and v["deck"] in DECK_ID and 1 <= v["stake"] <= 8
    # Schema 1's original serializer checks the Plasma ladder identifiers at
    # entry. Its card tokens and action rows are shared by every deck. Install
    # the actual game IDs before computing previews or invoking the policy.
    layout = dict(v, legal=legal, deck="b_plasma", stake=4)
    d = native_obs(layout)
    d["glob_i"][1:3] = (v["stake"], DECK_ID[v["deck"]])
    return augment(v, d), _rows(layout)[1]


class DeckPlayer:
    def __init__(self, p):
        self.model, _ = deploy(p)
        self.tag_weights = np.array(p["tag_weights"]) if "tag_weights" in p else None
        self.allow_skip = "gold_route" in p or "specialist_source" in p or "budget" in p or self.tag_weights is not None
        model=self.model
        if "gold_route" in p:
            from gold_refine import FixedRoute
            model=FixedRoute(model,[p["gold_route"]],set(p["missing_at_fit"]))
        elif "budget" in p:
            from achievement_budget import BudgetModel
            model=BudgetModel(model,[p["budget"]]);model.which=np.zeros(1,dtype=int)
        elif self.tag_weights is not None:
            from achievement_skip import NoAutomaticSkip
            model=NoAutomaticSkip(model)
        elif self.allow_skip:
            from achievement_specialist import ShopPolicy
            model=ShopPolicy(model)
        self.actor = Actor(p["w"], model, False, np.random.default_rng(45))
        if "vote_rules" in p:
            from achievement_vote import VoteActor
            self.actor=VoteActor(p)
        elif "phase_choices" in p:
            from achievement_phase_policy import RoutedActor
            self.actor=RoutedActor(p)
        if "blue_value" in p:
            from blue_build_value import Controller
            self.actor=Controller(self.actor,p)
        self.back, self.stake = p["back"], p["stake"]
        self.tactics=p.get("round_policy")
        self.search_stamp=None

    def act(self, v):
        assert (v["deck"], v["stake"]) == (self.back, self.stake)
        all_choices = arr(v, "legal")
        legal = [a for a in all_choices if (self.allow_skip or a != "skip") and not a.startswith("move_joker ")]
        jokers = arr(v, "jokers")
        if len(jokers) > 1 and v["state"] in ("SHOP", "BLIND_SELECT"):
            def estimate(js):
                return sum(math.log1p(score(w, b)[0]) for w, b in template(dict(v, jokers=js)))
            base = best = estimate(jokers)
            move = None
            for action in all_choices:
                if not action.startswith("move_joker "):
                    continue
                _, i, j = action.split()
                changed = jokers.copy()
                changed.insert(int(j), changed.pop(int(i)))
                value = estimate(changed)
                if value > best + .04:
                    best, move = value, action
            if move and best > base + .28:
                return move, "joker_order_preview"
        if len(legal) == 1:
            return legal[0], "forced"
        d, maps = encode_view(v, legal)
        # Match the released model's public composition scale for an ordinary deck.
        f = d["glob_f"]
        if not v.get("deck_catalog"):
            f[80:132] *= .5
        if not v.get("deck_catalog") and self.back == "b_checkered":
            f[80:106] *= 2
            f[106:132] = 0
        if self.back == "b_green":
            f[16] = f[36] = 0
        needed = max(1, v.get("blind", 0) - v["chips"])
        from native_hand_preview import visible_scores
        masks = [int(a.split()[1]) for a in legal if a.startswith("play ")]
        exact = visible_scores(v,masks) if masks else None
        if exact:
            metrics = {mask:(mean,lo,hi,chance) for mask,mean,lo,hi,chance in exact}
        else:
            metrics = {mask:(value,value,value,float(value>=needed)) for mask in masks
                       for value in [score(v,mask)[0]]}
        previews = {mask:row[0] for mask,row in metrics.items()}
        count = int(d["n_ops"])
        best = sorted(previews, key=lambda m: (-metrics[m][3],-previews[m],m.bit_count(),m))[:min(8,96-count)]
        rescue_mask = best[0] if best else None
        if exact and best:
            from native_candidates import training_shortlist
            shortlist = training_shortlist(v, previews, len(best))
            if shortlist:
                best = [mask for mask, *_ in shortlist]
                for mask, mean, low, high, chance in shortlist:
                    metrics[mask] = (mean,low,high,chance)
                    previews[mask] = mean
        if best:
            n = len(best)
            for k in ("ops", "ops_f"):
                d[k][n:n+count] = d[k][:count].copy()
            for i, mask in enumerate(best):
                size = mask.bit_count()
                points = previews[mask]
                lp = math.log1p(points)
                d["ops"][i] = [21, -1, size, size, mask, mask, 0, 0]
                _,low,high,chance=metrics[mask]
                d["ops_f"][i] = [lp,min(4,points/needed),chance,math.log1p(low),math.log1p(high),size/5,0]
            d["n_ops"] = np.int32(count+n)
        op, cm, _, _ = self.actor.act(One(d), np.array([True]))
        j = int(op[0])
        if self.tag_weights is not None and v["state"] == "BLIND_SELECT":
            from achievement_skip import features
            nt,no=int(d["n_tokens"]),int(d["n_ops"])
            option=features(d["glob_i"],d["glob_f"],d["tok_i"][:nt],d["tok_f"][:nt],d["ops"][:no],j)
            if option and option[1]@self.tag_weights>0:
                assert "skip" in legal
                return "skip","trained_tag_value"
        if j < len(best):
            action = f"play {best[j]}"
        else:
            mask = int(cm[0]) | (int(d["ops"][j, 5]) & 0xffffffff)
            action = maps[j-len(best)][mask]
        if rescue_mask is not None and action.startswith("play "):
            now = previews[int(action.split()[1])]
            high = previews[rescue_mask]
            if (metrics[rescue_mask][3]>=.99 and now < .95*needed) or (v["hands"]<=1 and v["discards"]==0 and now<high):
                return f"play {rescue_mask}", "visible_finish"
        if self.tactics and best and action.startswith(("play ","discard ")):
            stamp=(v["ante"],v["round"],int(v["hands"]<=1))
            if (self.search_stamp!=stamp and metrics[best[0]][3]<.95 and
                    previews[best[0]]*v["hands"]<1.4*needed):
                from public_round_policy import search_action
                self.search_stamp=stamp
                picked=search_action(v,action,legal,self.tactics)
                if picked!=action:return picked,"paired_round_search"
        assert action in legal
        return action, "trained_policy"
