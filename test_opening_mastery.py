"""Independent curriculum/gate tests; no experiment, checkpoint or rollout."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

import torch

import opening_mastery as m


class Toy(torch.nn.Module):
    """Already knows relative scores; learns an additive calibration bias."""
    def __init__(self, rank=True):
        super().__init__()
        self.teacher = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(1.)),
                                               torch.nn.Parameter(torch.tensor(2.))])
        self.other = torch.nn.Parameter(torch.tensor(0.))
        self.rank = rank
        self.calls = 0

    def teacher_module(self): return self.teacher

    def mastery_outputs(self, view, plays):
        self.calls += 1
        scores = torch.tensor(list(m.play_scores(view, plays).values())).float().log1p()
        pred = scores + self.teacher[0] + self.other
        # Pick just one true optimum, not all equal-score alternatives.
        logits = torch.zeros_like(scores)
        if self.rank: logits[(scores == scores.max()).nonzero()[-1].item()] = 1.
        return logits, pred


class OpeningMasteryTests(unittest.TestCase):
    def test_fixed_bank_unique_faces_public_and_winning_types(self):
        banks = m._banks()
        m._banks.cache_clear()
        self.assertEqual(m._banks(), banks)
        digest = hashlib.sha256(json.dumps(banks, separators=(',', ':')).encode('ascii')).hexdigest()
        self.assertEqual((m.SCHEMA, digest), ('opening-mastery/1',
                         '3014f0a8a81d8c27053c8a89419d7bd26e1bce5d3dc2a6cda80df7310e0d7692'))
        seen = set()
        for split, bank in enumerate(banks):
            for i, (kind, orig, shuffled, levels) in enumerate(bank):
                self.assertNotEqual(orig, shuffled)
                self.assertEqual(sorted(orig), sorted(shuffled))
                self.assertNotIn(orig, seen)
                seen.add(orig)
                for offset, faces in ((0, orig), (len(bank), shuffled)):
                    _, _, view, plays, scores = m._example(split, offset+i)
                    held = {(c['rank'], c['suit']) for c in view['hand']}
                    self.assertEqual(len(held), 8)
                    self.assertEqual(len(view['catalog']), 52)
                    self.assertTrue(all(c['remaining'] == ((c['rank'], c['suit']) not in held) for c in view['catalog']))
                    self.assertEqual({m._kind([faces[j] for _, j in a.targets]) for a, s in zip(plays, scores)
                                      if s == max(scores)}, {kind})

    def tiny(self, epochs=4):
        stack = ExitStack()
        stack.enter_context(patch.multiple(m, TRAIN_PER_KIND=1, EXAM_PER_KIND=1,
                                            EPOCH_SIZE=18, MAX_EPOCHS=epochs))
        m._banks.cache_clear()
        self.addCleanup(stack.close)
        self.addCleanup(m._banks.cache_clear)

    def test_paused_batch_restores_exact_model_and_metrics(self):
        self.tiny()
        run, ref = Toy(), Toy()
        states, control = [], []
        self.assertFalse(m.warmup(run, None, lambda: run.calls == 5, states.append, batch=3))
        self.assertEqual(len(states), 1)
        self.assertEqual(m.clean_progress(states[0])['samples'], 3)
        self.assertTrue(m.needs_warmup(states[0]))
        self.assertTrue(m.warmup(run, states[0], lambda: False, states.append, batch=3))
        self.assertTrue(m.warmup(ref, None, lambda: False, control.append, batch=3))
        self.assertEqual(len(states), 2)
        self.assertEqual(control, [states[-1]])
        self.assertGreater(states[-1]['samples'], 18)  # correct ranking alone was insufficient
        self.assertFalse(m.needs_warmup(states[-1]))
        self.assertEqual(m.clean_progress(states[-1]), states[-1])
        self.assertTrue(m.warmup(None, states[-1], None, None))
        self.assertEqual(run.other.item(), 0.)
        self.assertEqual(run.teacher[1].item(), 2.)
        self.assertEqual(run.teacher[0].item(), ref.teacher[0].item())
        self.assertTrue(all(p.grad is None for p in run.parameters()))

    def test_pause_in_exam_restarts_exam_not_training(self):
        self.tiny(epochs=1)
        model, states = Toy(), []
        self.assertFalse(m.warmup(model, None, lambda: model.calls >= 20, states.append, batch=2))
        paused, = states
        self.assertEqual((paused['samples'], paused['validated'], paused['metrics']), (18, 0, {}))
        weight = model.teacher[0].item()
        self.assertTrue(m.warmup(model, paused, lambda: False, states.append, batch=2))
        self.assertEqual(model.calls, 20 + 18)
        self.assertEqual(model.teacher[0].item(), weight)

    def test_hard_stop_cannot_skip_failed_exam(self):
        self.tiny(epochs=1)
        states = []
        model = Toy(rank=False)
        self.assertFalse(m.warmup(model, None, lambda: False, states.append, batch=3))
        self.assertEqual(len(states), 1)
        st = states[0]
        self.assertEqual((st['status'], st['validated'], st['samples']), ('limited', 18, 18))
        self.assertTrue(m.needs_warmup(st))
        self.assertFalse(m.warmup(None, st, None, None))
        with self.assertRaises(ValueError): m.clean_progress(dict(st, status='done'))

    def test_exact_threshold_per_kind_order_and_ties(self):
        good = {k: {o: dict(n=10, hits=9, log_error=.04) for o in m.ORDERS} for k in m.KINDS}
        st = dict(status='done', schema=m.SCHEMA, samples=m.EPOCH_SIZE, validated=m.EPOCH_SIZE, metrics=good)
        self.assertFalse(m.needs_warmup(st))
        for change in (dict(hits=8), dict(log_error=.041), dict(log_error=float('nan'))):
            bad = deepcopy(st)
            bad['metrics']['Pair']['shuffled'].update(change)
            with self.assertRaises(ValueError): m.clean_progress(bad)
        model = Toy()
        _, _, view, plays, scores = m._example(1, 0)  # high card, many equally good kickers
        self.assertGreater(scores.count(max(scores)), 1)
        logits, _ = model.mastery_outputs(view, plays)
        self.assertEqual(scores[int(logits.argmax())], max(scores))


if __name__ == '__main__': unittest.main()
