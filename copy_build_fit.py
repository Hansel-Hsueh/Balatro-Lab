"""Estimate the value of owned jokers from independent Blue Stake training games.

Each observation is taken as the policy enters a blind. Targets are written only
after the game ends. Validation holds out entire games. The fitted table can be
used at shops in both the simulator and the native player.
"""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

from az_campaign import read, seeds, sig, summ, write
from copy_session import OUT
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import Specialist, deploy


class BuildObserver(Specialist):
    def act(self, env, active):
        actions, cards, dest, _ = super().act(env, active)
        samples = {}
        for i in np.flatnonzero(active & (env.glob_i[:, 0] == 0)):
            if env.ops[i, actions[i], 0] != 0:
                continue
            ids = env.tok_i[i, :env.n_tokens[i]]
            values = env.tok_f[i, :env.n_tokens[i]]
            jokers = ids[:, 0] == 2
            hand = ids[:, 0] == 10
            f = env.glob_f[i]
            ids_owned = ids[jokers, 1].tolist()
            editions = np.bincount(ids[jokers, 5], minlength=5)[1:5]
            hand_levels = values[hand, 0]
            budget = np.clip(f[7], -1, 4)
            controls = np.r_[budget, min(1, budget), f[9:14], f[18:21], f[34:39],
                             f[155:161], np.log1p(hand_levels * 10), editions,
                             f[132:151], np.sort(values[jokers, 6])[-1:] if len(ids_owned) else [0]]
            samples[int(i)] = (ids_owned, controls.astype(np.float32).tolist())
        return actions, cards, dest, samples


def fit(samples, games, seed):
    # Two ridge slopes per joker allow early economic and late scoring cards to differ.
    # The control variables account for the observed score capacity, cash, hand levels,
    # editions and deck composition. Repeated observations in one game share a split.
    n = len(samples)
    ids = np.array([s[0] for s in samples])
    ante = np.array([s[1] for s in samples])
    owned = np.zeros((n, 150), dtype=np.float32)
    for i, (_, _, keys, _) in enumerate(samples):
        for k in keys:
            if 2 <= k < 152:
                owned[i, k - 2] += 1
    early = ((8 - ante) / 7)[:, None]
    controls = np.array([s[3] for s in samples])
    controls = np.column_stack([controls, controls * early, np.eye(8)[ante - 1]])
    y = np.array([[games[g]["win"], games[g]["ante"] > a or games[g]["win"]]
                  for g, a in zip(ids, ante)], dtype=float)
    groups = np.random.default_rng(seed).permutation(len(games))
    hold = np.isin(ids, groups[:len(groups) // 5])
    training = ~hold
    means, scales = controls[training].mean(0), controls[training].std(0).clip(.10)
    x = np.c_[owned, owned * (early - .5) * 2, (controls - means) / scales, np.ones(n)]
    # Equal weight per ante per game, incl. skipped blinds.
    counts = np.bincount(ids * 8 + ante - 1)
    w = 1 / counts[ids * 8 + ante - 1]
    penalty = np.r_[np.full(150, 17.), np.full(150, 40.),
                    np.full(controls.shape[1], 12.), .02]
    def regress(mask):
        xx = x[mask]
        weighted = xx.T * w[mask]
        return np.linalg.solve(weighted @ xx + np.diag(penalty), weighted @ y[mask])
    coef = regress(training)
    predict = (x[hold] @ coef).clip(0, 1)
    without = (x[hold, 300:] @ coef[300:]).clip(0, 1)
    metrics = dict(held_games=int(len(groups) // 5), held_states=int(hold.sum()),
                   brier=((predict - y[hold]) ** 2).mean(0).tolist(),
                   ablated_brier=((without - y[hold]) ** 2).mean(0).tolist())
    coef = regress(np.ones(n, dtype=bool))[:300].reshape(2, 150, 2)
    return coef.tolist(), metrics


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--p", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--tag", required=True)
    q.add_argument("--parts", type=int, default=12)
    q.add_argument("--batch", type=int, default=112)
    args = q.parse_args()
    d = OUT / args.out
    d.mkdir(exist_ok=True)
    plan = dict(tag=args.tag, parts=args.parts, batch=args.batch, parent=sig(args.p),
                fit_code=sig(__file__), split="entire game")
    if (d / "plan.json").exists():
        assert read(d / "plan.json") == plan
    else:
        write(d / "plan.json", plan)
    p = read(args.p)
    model, c = deploy(p)
    net = Delta()
    net.restore(p["delta"])
    net.eval()
    all_games, samples = [], []
    for k in range(args.parts):
        game_file = d / f"games{k + 1:02}.json"
        state_file = d / f"states{k + 1:02}.json"
        if not game_file.exists():
            cohort = seeds(args.tag, args.batch, k * args.batch)
            rows, traces = run(model, c, cohort, p["w"], 6, 1, args.batch, True, 6087 + k, 0, False,
                               stake=p["stake"], actor_cls=BuildObserver,
                               actor_kw=dict(config=p, net=net), skip=True)
            positions = [[j, a, keys, ctrl] for j, tr in enumerate(traces)
                         for a, ph, obs, _ in tr if obs is not None
                         for keys, ctrl in [obs]]
            write(state_file, positions)
            write(game_file, rows)
        else:
            rows, positions = read(game_file), read(state_file)
        offset = len(all_games)
        all_games.extend(rows)
        samples.extend((offset + j, a, keys, ctrl) for j, a, keys, ctrl in positions)
        print("Training games", len(all_games), "blind selections", len(samples), flush=True)
    table, held = fit(samples, all_games, 5103)
    write(d / "summary.json", dict(**summ(all_games), blind_entries=len(samples), validation=held))
    write(d / "build_table.json", dict(parent=plan["parent"], training=plan, held=held, coefficients=table))
    print(held, flush=True)


if __name__ == "__main__":
    main()
