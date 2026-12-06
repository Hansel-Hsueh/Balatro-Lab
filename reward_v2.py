"""V2 objective; all score units are chips actually awarded by the engine, never a preview."""
from dataclasses import dataclass, field
from typing import NamedTuple
import math
from agent import blind
from outcome import true_win


class Parts(NamedTuple):
    win: float
    boss: float
    progress: float
    surplus: float


@dataclass
class AnteRewards:
    won: bool = False
    bosses: set = field(default_factory=set)
    progress: dict = field(default_factory=dict)
    surplus: dict = field(default_factory=dict)
    boss_seen: set = field(default_factory=set)
    boss_onehand: set = field(default_factory=set)

    def step(self, v, method, n):
        w = float(true_win(v,method,n) and not self.won)
        self.won |= bool(w)
        boss = progress = surplus = 0.
        if v["state"] != "SELECTING_HAND":
            return Parts(w, boss, progress, surplus)
        b = blind(v)
        a, k, target = v["ante_num"], b.get("type"), b.get("score") or 0
        if not (1 <= a <= 8 and k in ("SMALL","BIG","BOSS") and target > 0):
            return Parts(w, boss, progress, surplus)
        if k == "BOSS":
            self.boss_seen.add(a)
        if method == "play":
            prev, post = v["round"]["chips"], n["round"]["chips"]
            ratio = max(0., post - prev) / target   # one hand; NOT the ending blind total
            if k == "BOSS" and ratio >= 1.:
                self.boss_onehand.add(a)
            if k == "BOSS" and a < 8 and a not in self.bosses and n["state"] in ("ROUND_EVAL","SHOP"):
                self.bosses.add(a); boss = .04
            # The progress record is shared across small/big/boss (also on an ante revisit).
            old = max(self.progress.get(a, 0.), min(1., max(0.,prev/target)))
            pot = min(1., max(0.,post/target))
            progress = .005 * max(0.,pot-old)
            self.progress[a] = max(pot,old)
            if not (k == "BOSS" and (a == 8 or w)):
                pot = .001 * math.log2(min(4.,max(1.,ratio)))
                old = self.surplus.get(a, 0.)
                surplus = max(0.,pot-old)
                self.surplus[a] = max(pot,old)
        return Parts(w,boss,progress,surplus)
