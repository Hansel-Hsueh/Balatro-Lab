"""Train and qualify the next naturally available stake on the other personal decks."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import secrets

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from az_campaign import Actor, K, ROOT, SHA, actioncode, az, make_env, read, seeds, sig, write
from copy_session import target
from ladder_disable import disabled_proof
from ladder_finetune import deploy
import ladder_store as store

LAB = ROOT / "runs/achievement-decks"
BACKS = "b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac b_painted b_anaglyph b_erratic".split()


def inventory():
    _, directory = target()
    data = store._table(store.read(directory / "1/profile.jkr"))
    return {k: {int(i): int(v) for i, v in entry.get("wins", {}).items() if v}
            for k, entry in data["deck_usage"].items()}


def stage_path(back, stake):
    assert back in BACKS and 1 <= stake <= 8
    return LAB / back / f"stake-{stake}"


def proof(row, checkpoint):
    a0, ph, boss, target_score, _, a1, next_ph, score, raw, won, defeated, bones, played, cc, bc, *_ = row
    p = dict(before_ante=int(a0), after_ante=int(a1), phase0=int(ph), phase1=int(next_ph),
             boss=bool(boss), played=bool(played), target=target_score, score=score,
             raw_won=bool(raw), run_won=bool(won), boss_defeated=bool(defeated),
             cleared_before=int(bc), cleared_after=int(cc),
             bones=bool(bones and target_score > 0 and score >= target_score*.25))
    if won and not played:
        game, action = checkpoint
        p["disabled_boss_clear"] = disabled_proof(game, action)
    return p


def episodes(m, c, p, cohort, training=False, key=0):
    deck, stake = p["back"], p["stake"]
    n = len(cohort)
    env = make_env(c, num_envs=n, seed=30481, backs=[deck], stakes=[stake],
                   endless=False, max_ante=8, threads=5, snapshot_prob=0.,
                   practice_prob=0., order_label_rate=0., allow_skip=False)
    env.set_seeds(list(range(n)), cohort)
    actor = Actor(p["w"], m, training, np.random.default_rng(key), look=0)
    active = np.ones(n, dtype=bool)
    tapes = [[] for _ in cohort]
    grad = np.zeros((n, K))
    rows = [None] * n
    while active.any():
        ops, cards, dest, gradients = actor.act(env, active)
        picked = np.asarray(env.ops)[np.arange(n), ops]
        audit = {}
        for i in np.flatnonzero(active):
            action = actioncode(picked[i], cards[i], dest[i])
            if not training:
                tapes[i].append(action)
            if env.glob_f[i, 0] == 1. and env.glob_f[i, 29] and picked[i, 0] == 6:
                audit[i] = (env.game(int(i)), action)
            if i in gradients and env.glob_i[i, 0] in (2, 3):
                grad[i] += gradients[i]
        _, done, trunc = env.step(ops, cards, dest)
        logs = {row[0]: row for row in env.pop_episodes()}
        last = env.audit_last()
        for i in np.flatnonzero(active & done):
            entry = logs[i]
            assert entry[1] == cohort[i] and entry[2:4] == (deck, stake)
            assert not trunc[i] and not entry[9] and not entry[10]
            transition = proof(last[i], audit.get(i))
            w = store.verdict(transition)
            assert bool(w) == bool(entry[5])
            rows[i] = dict(seed=cohort[i], back=deck, stake=stake, win=w,
                           proof=transition, error=False, truncated=False)
            if not training:
                rows[i]["tape"] = tapes[i]
            active[i] = False
        assert not np.any(trunc & active)
    assert env.invalid_actions() == 0
    return rows, grad


def check_gate(back, stake):
    d = stage_path(back, stake)
    p, protocol, rows = [read(d / k) for k in ("candidate.json", "protocol.json", "gate.json")]
    assert p["source"] == sig(__file__) and p["backbone"] == SHA and p["engine"] == sig(az.__file__)
    assert p["back"] == back and p["stake"] == stake
    assert protocol["sha256"] == store.sha(store.encode(p))
    assert protocol["back"] == back and protocol["stake"] == stake and protocol["minimum"] == 24
    assert len(rows) == len(set(protocol["seeds"])) == len(protocol["seeds"]) == 40
    assert {r["seed"] for r in rows} == set(protocol["seeds"])
    for r in rows:
        assert r["back"] == back and r["stake"] == stake and not r["error"] and not r["truncated"]
        assert store.verdict(r["proof"]) == r["win"] and r["replayed"]
    return sum(r["win"] for r in rows), p


def run(back, stake, tag):
    d = stage_path(back, stake)
    wins = inventory().get(back, {})
    assert stake == max(wins, default=0) + 1, (back, wins, stake)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "gate.json").exists():
        print("Existing gate", back, stake, check_gate(back, stake)[0], flush=True)
        return
    base = dict(back=back, stake=stake, backbone=SHA, engine=sig(az.__file__), source=sig(__file__),
                w=[0.] * K, algorithm="pretrained all-deck policy with fitted shop residual",
                parent=SHA, parent_native_wins=wins)
    if stake > 1:
        prev = stage_path(back, stake - 1)
        if (prev / "native-win.json").exists():
            count, parent = check_gate(back, stake - 1)
            assert count >= 24 and read(prev / "native-win.json")["back"] == back
            base.update(w=parent["w"], parent=store.sha(store.encode(parent)))
    model, cfg = deploy({})
    plan = dict(tag=tag, seed_groups=48, repetitions=2, rounds=4, back=back,
                stake=stake, parent=base["parent"], code=base["source"])
    if (d / "training-plan.json").exists():
        assert read(d / "training-plan.json") == plan
    else:
        write(d / "training-plan.json", plan)
    p = base
    train_seeds = set()
    for j in range(plan["rounds"]):
        ss = [s for s in seeds(tag, 48, 48*j) for _ in range(2)]
        train_seeds.update(ss)
        cp = d / f"fit-{j+1}.json"
        if cp.exists():
            p = read(cp)
            continue
        rows, gradients = episodes(model, cfg, p, ss, True, 4811+j)
        returns = np.array([r["win"] + .025 * min(8, r["proof"]["before_ante"]) for r in rows])
        adv = (returns[::2] - returns[1::2])
        direction = (adv[:, None] * (gradients[::2] - gradients[1::2])).mean(0)
        p = dict(p, w=(np.asarray(p["w"]) + .25 * direction / max(1, np.linalg.norm(direction))).clip(-1.4, 1.4).tolist(),
                 training_games=(j+1)*len(ss), distinct_training_seeds=len(train_seeds))
        write(d / f"train-{j+1}.json", rows)
        write(cp, p)
        print("Train", back, stake, j+1, sum(r["win"] for r in rows), "/", len(ss), flush=True)
    if (d / "protocol.json").exists():
        protocol = read(d / "protocol.json")
        assert read(d / "candidate.json") == p and protocol["sha256"] == store.sha(store.encode(p))
    else:
        write(d / "candidate.json", p)
        used = set(train_seeds)
        # Exclude previous formal panels and all stored training/development game seeds.
        for folder in [LAB, ROOT / ".runtime/copy60/ladder", ROOT / ".runtime/ladder_private"]:
            for f in folder.rglob("protocol.json"):
                used.update(read(f).get("seeds", []))
        used.update(read(ROOT / "runs/az_formal_01/panel.json")["seeds"])
        for folder in (ROOT / "runs/ladder", ROOT / "runs/ladder-copy60", LAB):
            for pat in ("*/games*.json", "*/*/train-*.json"):
                for f in folder.glob(pat):
                    used.update(r["seed"] for r in read(f))
        panel = set()
        while len(panel) < 40:
            s = "".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
            if s not in used:
                panel.add(s)
        protocol = dict(back=back, stake=stake, sha256=store.sha(store.encode(p)), seeds=sorted(panel),
                        minimum=24, before_wins=wins, one_attempt=True)
        write(d / "protocol.json", protocol)
    rows, _ = episodes(model, cfg, p, protocol["seeds"])
    for r in rows:
        g = az.Game(r["seed"], back, stake, False)
        for command in r["tape"]:
            g.step(command)
        assert g.is_terminal() and g.run_won == bool(r["win"])
        assert g.ante == r["proof"]["after_ante"] and g.chips == r["proof"]["score"]
        r["replayed"] = True
    write(d / "gate.json", rows)
    count, _ = check_gate(back, stake)
    write(d / "summary.json", dict(back=back, stake=stake, wins=count, n=40,
                                   minimum=24, candidate_sha256=protocol["sha256"], replayed=40))
    print("Formal", back, stake, count, "/40", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("back", choices=BACKS)
    q.add_argument("stake", type=int)
    q.add_argument("--tag")
    a = q.parse_args()
    run(a.back, a.stake, a.tag or f"COPY-DECK-{a.back}-{a.stake}-FIRST")
