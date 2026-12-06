"""Matched-seed training for strategic actions with the learned hand policy held fixed."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

from az_campaign import Actor, WEIGHTS, read, seeds, sig, summ, write
from copy_session import OUT
from ladder_e import Delta, Wrap
from ladder_checked import run
from ladder_finetune import deploy
from ladder_market import SurvivalLook


class MarketModel(Wrap):
    def __init__(self, base, delta, p, market):
        super().__init__(base, delta, p)
        self.market = market

    def encode(self, o, T=None, O=None):
        cls, tok, oe, logits = super().encode(o, T, O)
        x, ids = self.last[:2]
        extra = self.market(x, ids)
        phase = o.glob_i[:, 0]
        strategic = (phase == 0) | (phase == 2) | (phase == 3)
        self.addition = extra * strategic[:, None]
        self.value_at = self.base.value(cls).flatten().clamp(0, 1.25)
        return cls, tok, oe, logits + self.addition


class Explore:
    def __init__(self, model, rng):
        self.model = model
        self.rng = rng
        self.examined = self.replaced = 0
        self.pending = {}

    def close(self):
        pass

    def __call__(self, env, idx, o, logits, choices):
        x, ids = self.model.last[:2]
        for r, slot in enumerate(idx):
            if o.glob_i[r, 0].item() not in (0, 2, 3) or self.rng.random() > .68:
                continue
            n = int(o.n_ops[r])
            l = logits[r, :n]
            kinds = o.ops[r, :n, 0].numpy()
            eligible = (kinds < 17) & (l >= l[choices[r]] - 8)
            if not eligible[choices[r]] or eligible.sum() < 2:
                continue
            # The selected distribution is exactly the mixture optimized below.
            p = np.exp(np.clip((l - l[choices[r]]) / 1.30, -45, 0)) * eligible
            p = .94 * p / p.sum() + .06 * eligible / eligible.sum()
            j = int(self.rng.choice(n, p=p / p.sum()))
            self.examined += 1
            self.replaced += int(j != choices[r])
            choices[r] = j
            prior = np.where(eligible, l - self.model.addition[r, :n].numpy(), -10000.)
            self.pending[int(slot)] = (
                x[r, :n].numpy().astype(np.float16), ids[r, :n].numpy().astype(np.int16),
                prior.astype(np.float16), j, float(np.log(p[j])), float(self.model.value_at[r]))
        return choices


class MarketActor(Actor):
    def __init__(self, w, model, train, rng, look, *, p, delta, market):
        self.market_model = MarketModel(model, delta, p, market)
        super().__init__(w, self.market_model, False, rng, look=0)
        self.collect = Explore(self.market_model, rng) if train else None
        if self.collect:
            self.look = self.collect
        elif look:
            self.look = SurvivalLook(model, torch.load(WEIGHTS, map_location="cpu", weights_only=True),
                                     look, p["market"])

    def __del__(self):
        if hasattr(self, "market_model"):
            self.market_model.hk.remove()

    def act(self, env, active):
        if self.collect:
            self.collect.pending = {}
        op, cm, dest, _ = super().act(env, active)
        return op, cm, dest, self.collect.pending if self.collect else {}


def play(model, cfg, p, panel, batch, training=False, key=0):
    delta, market = Delta(), Delta()
    delta.restore(p["delta"])
    market.restore(p["market_delta"])
    delta.eval()
    market.eval()
    return run(model, cfg, panel, p["w"], 6 if training else p["guard"], p["level"],
               batch, training, key, 0 if training else p["look"], not training,
               stake=p["stake"], actor_cls=MarketActor,
               actor_kw=dict(p=p, delta=delta, market=market), skip=True)


def update(net, optimizer, rows, traces, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"]].append(row["win"] + .35 * sum(row["ret"][1:]))
    decisions, advantages = [], []
    for row, trajectory in zip(rows, traces):
        group = groups[row["seed"]]
        result = row["win"] + .35 * sum(row["ret"][1:])
        peers = (sum(group) - result) / (len(group) - 1)
        future = 0.
        for _, _, x, parts in reversed(trajectory):
            future += parts[0] + .35 * sum(parts[1:])
            if x is None:
                continue
            decisions.append(x)
            advantages.append(.55 * (result - peers) + .45 * (future - x[-1]))
    adv = np.array(advantages, dtype=np.float32)
    adv = ((adv - adv.mean()) / max(.08, adv.std())).clip(-3.5, 3.5)
    rng = np.random.default_rng(key)
    for _ in range(3):
        order = rng.permutation(len(adv))
        for off in range(0, len(order), 320):
            batch = order[off:off+320]
            width = max(len(decisions[j][1]) for j in batch)
            xs = np.zeros((len(batch), width, 111), np.float32)
            ids = np.zeros((len(batch), width), np.int64)
            prior = np.full((len(batch), width), -10000., np.float32)
            action, old_log = [], []
            for i, j in enumerate(batch):
                feat, centers, base, picked, logp, _ = decisions[j]
                n = len(base)
                xs[i, :n], ids[i, :n], prior[i, :n] = feat, centers, base
                action.append(picked)
                old_log.append(logp)
            base = torch.from_numpy(prior)
            mask = (base > -9000).float()
            bias = net(torch.from_numpy(xs), torch.from_numpy(ids))
            q = ((base + bias) / 1.30).softmax(-1)
            probability = .94 * q + .06 * mask / mask.sum(-1, keepdim=True)
            change = (probability[torch.arange(len(batch)), action].log() -
                      torch.tensor(old_log)).clamp(-4, 4)
            ratio = change.exp()
            weight = torch.from_numpy(adv[batch])
            loss = -torch.minimum(weight * ratio, weight * ratio.clamp(.82, 1.18)).mean()
            loss += .08 * change.square().mean() + .0008 * (q.detach() * bias.square()).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .75)
            optimizer.step()
    return len(adv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("verb", choices=["train", "dev", "gate"])
    parser.add_argument("--p", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="BLUE-MATCHED-MARKET-DEC03")
    parser.add_argument("--panel")
    parser.add_argument("--groups", type=int, default=64)
    parser.add_argument("--rep", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=32)
    a = parser.parse_args()
    d = OUT / a.out
    p = read(a.p)
    model, cfg = deploy(p)
    if a.verb != "train":
        assert p["market_rl_source"] == sig(__file__)
        d.mkdir(exist_ok=False)
        write(d / "candidate.json", p)
        if a.verb == "gate":
            from copy_curriculum import registry, checked, source_unchanged
            import copy_decisions
            s, _ = registry()
            checked(s, p["stake"], p)
            assert source_unchanged()
            copy_decisions.play = lambda m, c, config, panel, batch: play(m, c, config, panel, batch)[0]
            return copy_decisions.gate(s, p["stake"], p, model, cfg, d)
        panel = read(a.panel)["seeds"]
        write(d / "plan.json", dict(seeds=panel, file=sig(a.p)))
        rows, _ = play(model, cfg, p, panel, len(panel))
        write(d / "games01.json", rows)
        write(d / "summary.json", summ(rows))
        print("Development", summ(rows), flush=True)
        return
    assert a.rep >= 2
    d.mkdir(exist_ok=True)
    plan = dict(parent=sig(a.p), source=sig(__file__), tag=a.tag, groups=a.groups, repeats=a.rep,
                rounds=a.rounds, dev_checkpoints=[a.rounds//2, a.rounds],
                validation="compare on development 1; confirm its best once on development 2")
    if (d / "plan.json").exists():
        assert read(d / "plan.json") == plan
    else:
        write(d / "plan.json", plan)
    torch.manual_seed(601884)
    head = Delta()
    if p.get("market_delta"):
        head.restore(p["market_delta"])
    opt = torch.optim.AdamW(head.parameters(), lr=.0016, weight_decay=.006)
    last = max((int(f.stem[9:]) for f in d.glob("candidate*.json")), default=0)
    if last:
        p = read(d / f"candidate{last:02}.json")
        head.restore(p["market_delta"])
        opt.load_state_dict(torch.load(d / f"opt{last:02}.pt", weights_only=True))
    p = dict(p, market_delta=head.dump(), market_rl_source=sig(__file__))
    for i in range(last, a.rounds):
        started = time.monotonic()
        ss = [s for s in seeds(a.tag, a.groups, i*a.groups) for _ in range(a.rep)]
        rows, traces = play(model, cfg, p, ss, min(128, len(ss)), True, 72000+i)
        count = update(head, opt, rows, traces, 81998+i)
        p = dict(p, market_delta=head.dump(), market_training=dict(round=i+1, games=(i+1)*len(ss),
                                                                   unique=(i+1)*a.groups))
        write(d / f"games{i+1:02}.json", rows)
        torch.save(opt.state_dict(), d / f"opt{i+1:02}.pt")
        write(d / f"summary{i+1:02}.json", dict(**summ(rows), strategic_decisions=count))
        write(d / f"candidate{i+1:02}.json", p)
        print("Market fit", i+1, sum(r["win"] for r in rows), "/", len(ss),
              "decisions", count, "seconds", round(time.monotonic()-started, 1), flush=True)


if __name__ == "__main__":
    main()
