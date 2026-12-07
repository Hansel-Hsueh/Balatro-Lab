"""Regressions for snapshot throttling, static BC inputs and replayed actor credit."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from jackdaw.core import Game, IllegalActionError
from jackdaw.engine.actions import SelectBlind

import bc_data
import black_white_bc as bc
from bc_features import FeatureCache, load_batch
from bc_policy import encode_decision
from attention_spec import AttentionSpec
import lab_experiment as lab
import lab_fixed_pretrain as fixed
from lab_cpu import _groups
from lab_files import read_json
from player_actions import Move
from player_attention import BC_HEAD, PRIOR_HEAD, SPLIT_HEAD, PlayerAttention, _cached_layout, encode, fresh_model
from player_observation import project
from player_runner import EpisodeStepLimit, episode
from test_black_white_bc import PublicFixture, tape


class StaticFeaturesTests(PublicFixture, unittest.TestCase):
    def test_pinned_cache_preserves_shuffle_and_loss_without_reopening_trajectories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root/f'{i}.jsonl.gz' for i in range(3)]
            forced = dict(self.view, state='ROUND_EVAL')
            for i, path in enumerate(paths):
                tape(path, self.view, f'FEATURE{i}', action=['PlayHand', [0, 2]])
                rows, end, _ = bc_data.read_episode(path)
                rows += [dict(view=forced, action=['CashOut']),
                         dict(view=dict(self.view, money=20+i), action=['Discard', [1]])]
                end['steps'] = len(rows)
                with gzip.open(path, 'wt', encoding='utf8') as stream:
                    for row in [*rows, dict(end=end)]:
                        stream.write(json.dumps(row)+'\n')
            raw = bc_data.scan(paths)
            pinned = {e.path: e.sha256 for e in raw}
            with FeatureCache(root, 1) as cache:
                scratch = Path(cache.name)
                cached = bc_data.scan(paths, expected_digests=pinned, feature_cache=cache)
                self.assertEqual([x.identity() for x in cached], [x.identity() for x in raw])
                model = fresh_model(AttentionSpec(1, 2, 16), head_kind=BC_HEAD)
                with torch.no_grad():
                    model.head[-1].weight.fill_(.03)
                    model.discard_head[-1].weight.fill_(-.03)
                    model.family_gate[-1].weight[0].fill_(.03)
                for seed in (None, 67128, 67129):
                    expected = list(bc_data.batches(raw, 2, seed=seed, buffer_size=3))
                    with patch('bc_data.read_episode', side_effect=AssertionError('trajectory decoded again')):
                        actual = list(bc_data.batches(cached, 2, seed=seed, buffer_size=3))
                        for a, b in zip(expected, actual, strict=True):
                            self.assertFalse(any(hasattr(s, 'view') for s in b))
                            for x, y in zip(a, load_batch(b), strict=True):
                                z = encode_decision(x.view, x.actions, x.target)
                                self.assertEqual((y.target, y.resources), (z.target, z.resources))
                                torch.testing.assert_close(y.cat, z.cat, rtol=0, atol=0)
                                torch.testing.assert_close(y.num, z.num, rtol=0, atol=0)
                            ref_loss, ref_logits = bc.hard_action_loss(model, a)
                            loss, logits = bc.hard_action_loss(model, b)
                            torch.testing.assert_close((loss, logits), (ref_loss, ref_logits), rtol=0, atol=0)
                tape(paths[0], self.view, 'REPLACED', action=['Discard', [1]])
                with self.assertRaisesRegex(ValueError, 'changed after manifest'):
                    list(bc_data.batches(cached, 2))
                with self.assertRaisesRegex(ValueError, 'changed after source selection'):
                    bc_data.scan(paths, expected_digests=pinned, feature_cache=cache)
            self.assertFalse(scratch.exists())

    def test_layout_cache_reuses_same_actions_with_different_starts(self):
        actions = (Move('PlayHand', (('hand', 1),)), Move('SelectBlind'))
        _cached_layout.cache_clear()
        start = tuple(15 for _ in PlayerAttention._area_starts({}))
        _, first, _, _ = PlayerAttention.action_layout(start, actions)
        _, second, _, _ = PlayerAttention.action_layout(tuple(x+1 for x in start), actions)
        self.assertEqual((first.tolist(), second.tolist()), ([[16], [0]], [[17], [0]]))
        self.assertEqual(_cached_layout.cache_info().hits, 1)

    def test_imported_nonzero_padding_embedding_uses_original_semantics(self):
        model = fresh_model()
        with torch.no_grad():
            model.symbol.weight[0].fill_(.125)
        cat, num, _ = encode(self.view)
        ref = model.norm((model.symbol(cat)*model.field).sum(1)+model.num(num))
        got = model._entity_inputs(cat, num)
        torch.testing.assert_close(got, ref)


class EpisodeEfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sampled_actor_replays_order_and_epsilon_without_an_extra_draw(self):
        def game():
            g = Game.new('b_black', 1, 'CREDIT01')
            g.step(SelectBlind())
            g.debug_set_hand([g.debug_add(k) for k in ('H_2', 'S_3', 'D_4', 'C_7')])
            g.debug_add('j_hanging_chad')
            g.debug_set(hands=1)
            return g

        actions = [Move('PlayHand', (('hand', 0), ('hand', 1))),
                   Move('PlayHand', (('hand', 2), ('hand', 3)))]
        for head in (SPLIT_HEAD, PRIOR_HEAD, BC_HEAD):
            with self.subTest(head=head):
                model = fresh_model(AttentionSpec(1, 2, 16), head_kind=head)
                if head == PRIOR_HEAD:
                    with torch.no_grad():
                        model.order_switch.bias.fill_(6.)
                        model.value[-1].bias.fill_(.185)
                results = []
                for sample_steps in (0, 1):
                    rng = np.random.default_rng(56)
                    trace = []
                    with (patch('player_runner.Game.new', return_value=game()),
                          patch('player_runner.moves', return_value=actions),
                          patch('player_runner.behavior_choices', return_value=actions)):
                        r, grads = episode(model, 'CREDIT01', rng, training=True, back='b_black', stake=1,
                                           epsilon=.25, entropy_coef=.03, sample_steps=sample_steps,
                                           bill=lambda *_: .625, observe=lambda _, m, args, *rest: trace.append((m,args)))
                    results.append((r, trace, rng.integers(10000), grads))
                direct, sampled = results
                self.assertEqual(direct[:3], sampled[:3])
                self.assertEqual(direct[0]['steps'], 1)
                for a, b in zip(direct[-1], sampled[-1], strict=True):
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                if head == PRIOR_HEAD:
                    grads = dict(zip(dict(model.named_parameters()), sampled[-1]))
                    self.assertGreater(grads['order_switch.bias'].abs().item(), 0)

    def test_split_only_scores_selected_family_and_rescores_after_rejection(self):
        g = Game.new('b_black', 1, 'LAZY0001')
        g.step(SelectBlind())
        g.debug_set(hands=1)
        v = project(g.player_view(9))
        end = dict(v, state='GAME_OVER')
        play = [Move('PlayHand', (('hand', i),)) for i in (0, 1)]
        discard = [Move('Discard', (('hand', i),)) for i in (0, 1)]
        submitted = []

        class World:
            def player_view(self, _key):
                return end if len(submitted) == 2 else v

            def step(self, action):
                submitted.append(action)
                if len(submitted) == 1:
                    raise IllegalActionError('test rejection')

        model = fresh_model(AttentionSpec(1, 2, 16), head_kind=SPLIT_HEAD)
        with torch.no_grad():
            model.family_gate.bias.copy_(torch.tensor([-1., 1., -1.]))
        with (patch('player_runner.Game.new', return_value=World()),
              patch('player_runner.project', side_effect=lambda value: value),
              patch('player_runner.moves', return_value=play+discard),
              patch.object(model, 'score_family', wraps=model.score_family) as score):
            result, _ = episode(model, 'LAZY0001', np.random.default_rng(2), back='b_black', stake=1,
                                bill=lambda *_: 0.)
        self.assertEqual(result['reject'], 1)
        self.assertEqual([a[0] for a in submitted], ['Discard', 'Discard'])
        self.assertEqual(score.call_count, 1)  # two candidates first; remaining singleton needs no ranker
        self.assertEqual(score.call_args.args[1:3], (discard, 1))


class WorkerEfficiencyTests(unittest.TestCase):
    def test_hybrid_pool_keeps_e_cores_sharing_fast_llc(self):
        cpus = [(0, 0, 0, 0, 1), (1, 0, 0, 0, 1), (2, 0, 1, 0, 0), (3, 0, 2, 1, 0)]
        fast, shared = _groups(cpus)
        self.assertEqual(fast, cpus[:2])
        self.assertEqual(shared, cpus[:3])
        self.assertEqual(_groups(cpus[:2]), ([], []))

    def test_fixed_parallel_validation_keeps_seed_order_and_frozen_rewards(self):
        cfg = lab.config(lab.DEFAULT | dict(rate=.0003, gamma=.5, entropy_coef=.01, sample_steps=2))
        settings = dict(back='b_black', stake=1, slot='pool', seed=621, rounds=2, train_size=2, valid_size=8,
                        model_spec=dict(layers=1, heads=2, width=16), config=cfg)
        results = []
        for workers in (1, 2):
            with TemporaryDirectory() as tmp, patch.dict(os.environ, BALATRO_LAB_WORKERS=str(workers),
                                                         BALATRO_LAB_TORCH_THREADS='1'):
                directory = Path(tmp)
                if workers == 1:
                    status = fixed.run(directory, settings, resume=False)
                else:
                    marker = directory/'pause'
                    validate = fixed.EpisodePool.validate

                    def stop_after_prefix(pool, model, items, *, should_stop, on_result):
                        def record(result):
                            on_result(result)
                            marker.touch()
                        return validate(pool, model, items, should_stop=should_stop, on_result=record)

                    with patch.object(fixed.EpisodePool, 'validate', stop_after_prefix):
                        paused = fixed.run(directory, settings, resume=False)
                    self.assertEqual((paused['status'], paused['round'], paused['validated']), ('paused', 0, 1))
                    marker.unlink()
                    status = fixed.run(directory, settings, resume=True)
                results.append((status, read_json(directory/'latest.json'), read_json(directory/'best.json')))
        self.assertEqual(*results)

    def test_workbench_keeps_only_recent_traces_and_flushes_on_end(self):
        cfg = lab.DEFAULT | dict(every=0)
        checkpoints = []
        recorded = []
        original = lab.TrainingPulse.observer

        def observer(pulse, tape):
            recorded.append(tape is not None)
            return original(pulse, tape)

        def play(model, *_args, **_kwargs):
            return dict(win=0, ante=1, steps=1), [torch.zeros_like(p) for p in model.parameters()]

        def save(path, value, **kw):
            if path.name == 'latest.json':
                checkpoints.append(value['games'])
            return write(path, value, **kw)

        write = lab.save
        with (TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)),
              patch.dict(os.environ, BALATRO_LAB_WORKERS='1', BALATRO_LAB_MINIBATCH='10'),
              patch.object(lab, 'CHECKPOINT_INTERVAL', 3600.), patch.object(lab.TrainingPulse, 'observer', observer),
              patch('player_runner.episode', side_effect=play)):
            d = lab.selection('b_black', 1, 'test')
            write(d/'latest.json', lab.blank_checkpoint('b_black', 1, 'test', cfg, lab.DEFAULT_SPEC))
            with patch.object(lab, 'save', side_effect=save):
                lab.run('b_black', 1, 'test', 'batch', 20)
            self.assertEqual(checkpoints, [20])
            self.assertEqual(recorded, ([False]*2 + [True]*8)*2)
            self.assertEqual({read_json(p)['games'] for p in d.glob('train-trace-*.json')}, set(range(13,21)))


    def test_failed_minibatch_flushes_only_the_prior_completed_batch(self):
        called = 0

        def play(model, *_args, **_kwargs):
            nonlocal called
            called += 1
            if called == 4:
                raise EpisodeStepLimit('invalid fourth game')
            return dict(win=0, ante=1, steps=1), [torch.zeros_like(p) for p in model.parameters()]

        with (TemporaryDirectory() as tmp, patch.object(lab, 'DATA', Path(tmp)),
              patch.dict(os.environ, BALATRO_LAB_WORKERS='1', BALATRO_LAB_MINIBATCH='2'),
              patch.object(lab, 'CHECKPOINT_INTERVAL', 3600.),
              patch('player_runner.episode', side_effect=play)):
            ident = dict(back='b_black', stake=1, slot='test')
            d = lab.selection(**ident)
            cp = lab.blank_checkpoint(**ident, cfg=lab.DEFAULT | dict(every=0), spec=lab.DEFAULT_SPEC)
            lab.save(d/'latest.json', cp)
            with self.assertRaisesRegex(EpisodeStepLimit, 'invalid fourth game'):
                lab.run(**ident, mode='batch', count=4)
            self.assertEqual(read_json(d/'latest.json')['games'], 2)
            self.assertEqual({read_json(p)['games'] for p in d.glob('train-trace-*.json')}, {1, 2})


if __name__ == '__main__':
    unittest.main()
