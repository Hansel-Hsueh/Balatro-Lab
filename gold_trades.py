"""Learn full-inventory joker trades from matched, complete Gold Stake continuations."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".runtime/copyfast/python"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from achievement_decks import proof
from az_campaign import Actor, actioncode, make_env, read, seeds, sig, write
from gold_route import Route
from ladder_finetune import deploy
from ladder_store import encode, sha, verdict
from native_visible import CENTER, J


BASE = ROOT / "runs/gold-collection/checkered-route-1"
OUTPUT = ROOT / "runs/gold-collection/checkered-matched-trades"
OPTIONS = [
    "business mail trading reserved_parking to_the_moon golden satellite gift cloud_9 rocket",
    "green_joker ride_the_bus supernova red_card trousers hiker square flash",
    "blueprint brainstorm hanging_chad photograph sock_and_buskin baseball",
    "arrowhead bloodstone tribe ancient smeared rough_gem crafty droll",
    "bull stuntman blue_joker wee odd_todd banner scary_face",
    "card_sharp blackboard cavendish acrobat ramen hologram constellation throwback stencil",
    "mr_bones luchador burglar troubadour mime",
]
GROUPS = [{CENTER["j_"+key] for key in names.split()} for names in OPTIONS]


def ordinary_env(cfg, n):
    return make_env(cfg, num_envs=n, seed=9174, backs=["b_checkered"], stakes=[8], endless=False,
                    max_ante=8, threads=5, snapshot_prob=0., practice_prob=0., order_label_rate=0., allow_skip=True)


def actor(model, p):
    residual = Route(model, [p["gold_route"]], set(p["missing_at_fit"]))
    residual.which = 0
    return Actor(p["w"], residual, False, np.random.default_rng(3314))


def offers(e, i, choice, missing):
    phase = int(e.glob_i[i, 0])
    if phase not in (2, 3):
        return []
    f = e.glob_f[i]
    rows = e.ops[i, :e.n_ops[i]]
    if f[11] + .001 < f[10] or not 0 < f[11] or rows[choice, 0] not in (8, 9, 10, 11, 12, 13, 15, 16):
        return []
    ids = e.tok_i[i, :e.n_tokens[i]]
    ft = e.tok_f[i, :len(ids)]
    held = np.flatnonzero(ids[:, 0] == 2)
    sell = {int(row[1]): j for j, row in enumerate(rows) if row[0] == 6}
    kind, zone = (8, 4) if phase == 2 else (15, 7)
    direct = {int(row[1]) for row in rows if row[0] == kind}
    goods = np.flatnonzero((ids[:, 0] == zone) & (ids[:, 1] >= 2) & (ids[:, 1] < 152))
    cash, ante = float(f[7])*25, float(f[0])
    pairs = []
    for t in goods:
        if t in direct:
            continue
        new = int(ids[t, 1])
        cost = float(ft[t, 2])*10 if phase == 2 else 0.
        for h in held:
            if h not in sell or ids[h, 5] == 4 or not 2 <= ids[h, 1] < 152:
                continue
            net_cost = cost - float(ft[h, 3])*10
            if cash - net_cost < float(f[31])*20 - .001:
                continue
            old = int(ids[h, 1])
            synergy = {int(ids[x, 1]) for x in held if x != h}
            def pairing(k):
                return float(k == CENTER["j_photograph"] and CENTER["j_hanging_chad"] in synergy or
                             k == CENTER["j_hanging_chad"] and CENTER["j_photograph"] in synergy or
                             k == CENTER["j_bloodstone"] and CENTER["j_oops"] in synergy)
            new_gain, sell_gain = (float(ft[x, 26]) for x in (t,h))
            groups = [float(new in group)-float(old in group) for group in GROUPS]
            premium = int(new in missing)-int(old in missing)
            position = [
                1., ante, min(cash/25, 2.5), min(float(f[156]), 2.5), min(float(f[159]), 2.5),
                float(phase == 3), net_cost/10, max(0., min(1., (25-cash+net_cost)/25)), new_gain, sell_gain,
                (new_gain+sell_gain)*ante, float(ft[t, 18]-ft[h, 18]), float(ft[t, 16]-ft[h, 16]),
                float(ft[t, 15]), pairing(new)-pairing(old), premium*ante,
                *[float(ids[t, 5] == ed)-float(ids[h, 5] == ed) for ed in (1, 2, 3)],
                *groups, *[g*ante for g in groups], *ft[h, 4:7].tolist(),
            ]
            # Rank examples before counterfactual training; outcomes are always
            # measured after reaching a terminal state in each possible future.
            rank = new_gain + sell_gain + .40*position[14] + .18*groups[2] + .14*groups[3] - .03*net_cost
            buy = f"buy {int(ids[t, 7])}" if phase == 2 else f"pick {int(ids[t, 7])} 0"
            identity = (phase, round(ante*8), round(float(f[1])*24), int(ids[t, 7]), new, int(ids[t, 5]),
                        tuple(int(ids[x, 1]) for x in held if x != h))
            pairs.append((rank, np.asarray(position), sell[h], f"sell_joker {int(ids[h, 7])}", buy, identity))
    return sorted(pairs, key=lambda option: -option[0])


def guard(e, policy, active, nworlds):
    ix = active & ((e.n_ops != 1) | (e.ops[:, 0, 2] > 0) | (e.ops[:, 0, 6] > 0))
    policy.m.which = np.zeros(int(ix.sum()), dtype=int)
    op, cm, dst, _ = policy.act(e, active)
    move = np.asarray(e.guard_moves(op.tolist(), cm.tolist(), dst.tolist(), nworlds, 1))
    return move[:, 0].astype(np.int32), move[:, 1].astype(np.uint32), move[:, 2].astype(np.int32)


def collect(m, cfg, p, wave, missing, wanted):
    n = 56
    e = ordinary_env(cfg, n)
    ss = seeds(f"CHECKERED-TRADE-TRAIN-W{wave}", 6000)
    e.set_seeds(list(range(n)), ss[:n])
    actors = actor(m, p)
    pos, generation = n, list(range(n))
    seen = set()
    result = []
    rng = np.random.default_rng(6338+wave)
    for _ in range(12000):
        active = np.ones(n, bool)
        op, cm, dst = guard(e, actors, active, 4)
        for i in rng.permutation(n):
            k = (generation[i], round(float(e.glob_f[i, 0])*8))
            if k in seen or rng.random() > .65:
                continue
            found = offers(e, i, int(op[i]), missing)
            if not found:
                continue
            # The incumbent is one legal action; after it, all branches follow
            # the same fixed policy. A sale is committed only with a legal buy.
            g = e.game(int(i))
            reference = actioncode(e.ops[i, op[i]], cm[i], dst[i])
            ranked = [found[0]]
            if len(found) > 1:
                ranked.append(found[int(rng.integers(1, min(len(found), 5)))])
            valid = []
            for option in ranked:
                check = g.clone()
                check.step(option[3])
                if option[4] in check.legal_codes():
                    valid.append(option)
            if not valid:
                continue
            seen.add(k)
            result.append((g, reference, valid, ss[k[0]], k[1]))
            if len(result) == wanted:
                assert e.invalid_actions() == 0
                return result
        _, done, tr = e.step(op, cm, dst)
        assert not np.any(tr)
        e.pop_episodes()
        ids = np.flatnonzero(done).tolist()
        if ids:
            assert pos+len(ids) <= len(ss)
            e.set_seeds(ids, ss[pos:pos+len(ids)])
            for j, i in enumerate(ids):
                generation[i] = pos+j
            pos += len(ids)
    raise RuntimeError("required number of natural full-inventory cases not reached")


def outcome_batch(m, cfg, p, jobs, missing):
    n = len(jobs)
    e = ordinary_env(cfg, n)
    e.install_worlds([world for _, world in jobs])
    active = np.ones(n, bool)
    actors = actor(m, p)
    results = {}
    for _ in range(1400):
        if not active.any():
            break
        op, cm, dst = guard(e, actors, active, 6)
        snap = {}
        for i in np.flatnonzero(active & (e.glob_f[:, 0] == 1.) & (e.glob_f[:, 29] > .5) & (e.glob_i[:, 0] == 1)):
            snap[i] = (e.game(int(i)), actioncode(e.ops[i, op[i]], cm[i], dst[i]))
        _, done, tr = e.step(op, cm, dst)
        assert not np.any(active & tr)
        end = {r[0]:r for r in e.pop_episodes()}
        audit = e.audit_last()
        for i in np.flatnonzero(active & done):
            pr = proof(audit[i], snap.get(i))
            won = int(verdict(pr))
            assert bool(won) == end[i][5] and not end[i][9] and not end[i][10]
            carries = 0
            if won:
                g, move = snap[i]
                g.step(move)
                assert g.is_terminal() and g.run_won
                keys = {v for k, v in g.canonical().items() if k.startswith("jokers.") and k.endswith(".key") and v in J}
                carries = len(keys & missing)
            results[jobs[i][0]] = (won, carries, pr["before_ante"])
            active[i] = False
    assert not active.any() and e.invalid_actions() == 0
    return results


def train_wave(m, cfg, p, wave, plan):
    missing = set(p["missing_at_fit"])
    cases = collect(m, cfg, p, wave, {CENTER[k] for k in missing}, plan["cases"])
    rows = []
    pending, terminal = [], {}
    for i, (root, reference, opts, source_seed, ante) in enumerate(cases):
        for w in range(plan["worlds"]):
            sample = root.clone()
            sample.resample_hidden(f"CHECKERED-TRADE-{wave}-{i}-{w}")
            for j, actions in enumerate([(reference,)] + [(v[3],v[4]) for v in opts]):
                branch = sample.clone()
                for act in actions:
                    branch.step(act)
                assert not branch.is_terminal()
                pending.append(((i,w,j),branch))
                if len(pending) == 96:
                    terminal.update(outcome_batch(m, cfg, p, pending, missing))
                    pending = []
        rows.append(dict(seed=source_seed, ante=ante, incumbent=reference,
                         options=[dict(actions=[op[3],op[4]],features=op[1].tolist()) for op in opts]))
    if pending:
        terminal.update(outcome_batch(m, cfg, p, pending, missing))
    for i, row in enumerate(rows):
        row["branches"] = [[terminal[i,w,j] for j in range(len(row["options"])+1)] for w in range(plan["worlds"])]
    return rows


def fit(rows):
    def utility(endpoint):
        win, carries, ante = endpoint
        return win*(1+.035*carries)+.018*min(8,ante)
    def matrix(cs):
        X, y = [], []
        for row in cs:
            for j, opt in enumerate(row["options"]):
                X.append(opt["features"])
                y.append(np.mean([utility(v[j+1])-utility(v[0]) for v in row["branches"]]))
        return np.array(X), np.array(y)
    def ridge(X,y):
        scale = np.maximum(.28, X.std(0))
        scale[0] = 1.
        raw = X/scale
        return np.linalg.solve(raw.T@raw+18.*np.eye(raw.shape[1]),raw.T@y)/scale
    keys = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(87954)
    rng.shuffle(keys)
    hold = set(keys[:max(1,len(keys)//5)])
    X,y = matrix([r for r in rows if r["seed"] not in hold])
    test, obs = matrix([r for r in rows if r["seed"] in hold])
    coef = ridge(X,y)
    pred = test@coef
    eligible = pred > .075
    XX,yy = matrix(rows)
    return ridge(XX,yy).tolist(), dict(pairs=len(yy), held_pairs=len(obs), held_eligible=int(eligible.sum()),
        held_observed_gain=float(obs[eligible].mean()) if eligible.any() else None,
        held_mse=float(np.mean((pred-obs)**2)), constant_mse=float(np.mean((obs-y.mean())**2)))


def main():
    q=argparse.ArgumentParser()
    q.add_argument("--waves",type=int,default=12)
    args=q.parse_args()
    before=read(BASE/"decision.json")
    choice=max(before["results"],key=lambda k:(before["results"][k]["wins"],before["results"][k]["potential_carries"]))
    p=read(BASE/f"candidate{int(choice):02}.json")
    OUTPUT.mkdir(exist_ok=True)
    plan=dict(parent=sha(encode(p)), source=sig(__file__), cases=32, worlds=5, waves=args.waves,
              target="paired ordinary terminal wins, late ante survival and missing jokers carried at gold victory")
    if (OUTPUT/"plan.json").exists():
        assert plan==read(OUTPUT/"plan.json")
    else:
        write(OUTPUT/"plan.json",plan)
    m,cfg=deploy(p)
    all_rows=[]
    for wave in range(args.waves):
        fp=OUTPUT/f"wave{wave+1:02}.json"
        if not fp.exists():
            write(fp,train_wave(m,cfg,p,wave,plan))
        rr=read(fp)
        all_rows.extend(rr)
        coef,stats=fit(all_rows)
        write(OUTPUT/f"candidate{wave+1:02}.json",dict(p,matched_trade=coef,trade_training=plan,
              trade_round=wave+1,minimum_gain=.075))
        write(OUTPUT/f"fit{wave+1:02}.json",stats)
        print("Checkered matched trades",wave+1,stats,flush=True)


if __name__=="__main__":
    main()
