"""Evaluate trained shop policies on development panels, then the pinned copy ladder gate."""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

from az_campaign import Actor, ROOT, WEIGHTS, read, write, sig, summ
from copy_session import OUT
from copy_shop import ShopChoices
from ladder_checked import run
from ladder_e import Delta
from ladder_finetune import deploy
from ladder_market import SurvivalLook
from ladder_options import NetOptions, fingerprint
from ladder_store import encode, sha


class PortfolioActor(Actor):
    def __init__(self, w, model, train, rng, look, *, p, net, stats):
        self.core = NetOptions(model, net, p, np.asarray([p["option"]], dtype=np.float32))
        self.core.which = 0
        # NetOptions normally indexes one row per env. Broadcasting the same
        # frozen option across every decision also supports native batch size 1.
        self.advisor = ShopChoices(p["build_table"], p["strength"]) if p.get("build_table") else None
        self.stats = stats
        super().__init__(w, self.core, False, rng, look=0)
        if look:
            self.look = SurvivalLook(model, torch.load(WEIGHTS, map_location="cpu", weights_only=True),
                                     look, p["market"])

    def act(self, env, active):
        ori = np.asarray(env.ops)
        nontrivial = active & ((env.n_ops != 1) | (ori[:, 0, 2] > 0) | (ori[:, 0, 6] > 0))
        self.core.which = np.zeros(nontrivial.sum(), dtype=int)
        op, cards, dest, grads = super().act(env, active)
        if self.advisor:
            for i in np.flatnonzero(active & np.isin(env.glob_i[:, 0], [2, 3])):
                obs = {k: getattr(env, k)[i] for k in
                       ("glob_i", "glob_f", "tok_i", "tok_f", "ops", "n_ops", "n_tokens")}
                j = self.advisor.choose(int(i), obs, int(op[i]))
                if j != op[i]:
                    op[i], cards[i], dest[i] = j, 0, 0
            self.stats.update(self.advisor.counts)
        return op, cards, dest, grads

    def __del__(self):
        if hasattr(self, "core"):
            self.core.hk.remove()


def games(model, cfg, p, panel, batch):
    assert p["portfolio_source"] == source() and p["option_code"] == fingerprint()
    net = Delta()
    net.restore(p["delta"])
    net.eval()
    stats = {}
    rows, _ = run(model, cfg, panel, p["w"], p["guard"], p["level"], batch, False, 0,
                  p["look"], True, stake=p["stake"], actor_cls=PortfolioActor,
                  actor_kw=dict(p=p, net=net, stats=stats), skip=True)
    print("Shop choices", stats, flush=True)
    return rows


def source():
    return {f: sig(ROOT / f) for f in ("copy_portfolio.py", "copy_shop.py", "native_visible.py")}


def main():
    q = argparse.ArgumentParser()
    q.add_argument("verb", choices=["dev", "gate"])
    q.add_argument("--p", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--panel")
    q.add_argument("--table")
    q.add_argument("--strength", type=int, choices=[1, 2], default=1)
    a = q.parse_args()
    p = read(a.p)
    if "portfolio_source" not in p:
        p = dict(p, portfolio_source=source(), option=p.get("option", [0.] * 22),
                 option_code=p.get("option_code", fingerprint()), strength=a.strength)
        if a.table:
            table = read(a.table)
            p.update(build_table=table["coefficients"], table_sha256=sig(a.table))
    else:
        assert a.table is None and p["portfolio_source"] == source()
    d = OUT / a.out
    d.mkdir(exist_ok=False)
    write(d / "candidate.json", p)
    m, c = deploy(p)
    if a.verb == "gate":
        from copy_curriculum import registry, checked, source_unchanged
        import copy_decisions
        s, _ = registry()
        n = p["stake"]
        checked(s, n, p)
        assert source_unchanged()
        copy_decisions.play = games
        return copy_decisions.gate(s, n, p, m, c, d)
    panel = read(a.panel)["seeds"]
    write(d / "plan.json", dict(seeds=panel, candidate_sha256=sha(encode(p))))
    rows = games(m, c, p, panel, len(panel))
    write(d / "games01.json", rows)
    write(d / "summary.json", summ(rows))
    print(summ(rows), flush=True)


if __name__ == "__main__":
    main()
