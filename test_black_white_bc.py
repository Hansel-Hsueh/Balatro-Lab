"""Executed-action supervision, complete-episode isolation and safe BC resume."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind

import bc_data as data
import black_white_bc as bc
from bc_policy import BC_SPEC
from player_actions import behavior_choices
from player_attention import BC_HEAD, dump, fresh_model, restore
from player_observation import project


def tape(path, view, seed, *, action=None, end_changes=None):
    action = action or behavior_choices(view)[0].engine()
    end = dict(seed=seed, steps=1, win=False,
               proof=dict(clear=False, before_ante=view['ante_num'], after_ante=view['ante_num'],
                          state='GAME_OVER', boss_status='CURRENT', target=None, score=0,
                          raw_won=False, mr_bones=False))
    end.update(end_changes or {})
    row = dict(view=view, action=action, choice=9999, count=1)
    with gzip.open(path, 'wt', encoding='utf8') as f:
        f.write(json.dumps(row)+'\n')
        f.write(json.dumps({'end': end})+'\n')
    return row


class PublicFixture:
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g = Game.new('b_black', 1, 'BCDATA01')
        g.step(SelectBlind())
        g.debug_set_hand([g.debug_add(k) for k in ('H_A', 'D_2', 'S_A')])
        cls.view = project(g.player_view(7))


class BehaviorCloneDataTests(PublicFixture, unittest.TestCase):
    def test_actual_action_is_label_even_when_teacher_index_changes(self):
        row = dict(view=self.view, action=['Discard', [1]], choice=0, count=99999,
                   teacher_probabilities=[.99, .01])
        original = data.decision(row)
        self.assertEqual(original.actions[original.target].engine(), row['action'])
        reversed_actions = tuple(reversed(behavior_choices(self.view)))
        with patch.object(data, 'behavior_choices', return_value=reversed_actions):
            remapped = data.decision(row)
        self.assertNotEqual(remapped.target, original.target)
        self.assertEqual(remapped.actions[remapped.target].engine(), row['action'])
        row['action'] = ('Discard', (1,))
        self.assertEqual(data.decision(row).target, original.target)
        row['action'] = ['Discard', [999]]
        with self.assertRaisesRegex(ValueError, 'match exactly one'):
            data.decision(row)

    def test_complete_terminal_and_steps_required(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'case.jsonl.gz'
            row = tape(path, self.view, 'CASE0001')
            self.assertEqual(data.scan([path])[0].steps, 1)
            for changes in ({'steps': 2}, {'win': True}, {'proof': {}}, {'seed': ''}):
                tape(path, self.view, 'CASE0001', end_changes=changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    data.scan([path])
            tape(path, self.view, 'CASE0001')
            rows, terminal, _ = data.read_episode(path)
            terminal['proof']['state'] = 'SELECTING_HAND'
            tape(path, self.view, 'CASE0001', end_changes=terminal)
            with self.assertRaisesRegex(ValueError, 'must end at GAME_OVER'):
                data.scan([path])
            with gzip.open(path, 'wt') as f:
                f.write(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError, 'terminal record'):
                data.scan([path])
            tape(path, self.view, 'CASE0001')
            with gzip.open(path, 'at') as f:
                f.write(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError, 'after terminal'):
                data.scan([path])

    def test_seed_split_precedes_samples_and_rejects_overlap(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f'{i}.jsonl.gz' for i in range(4)]
            for i, path in enumerate(paths):
                tape(path, self.view, f'SEED000{i}')
            episodes = data.scan(paths)
            train, valid = data.split_episodes(episodes, fraction=.25, seed=13)
            train2, valid2 = data.split_episodes(list(reversed(episodes)), fraction=.25, seed=13)
            self.assertEqual([e.seed for e in train], [e.seed for e in train2])
            self.assertEqual([e.seed for e in valid], [e.seed for e in valid2])
            self.assertFalse({e.seed for e in train} & {e.seed for e in valid})
            with self.assertRaisesRegex(ValueError, 'duplicate episode seed'):
                data.split_episodes(episodes[:2], episodes[1:])
            modified = data.Episode(paths[0], 'DIFFERENT', 1, '0'*64, 'b_red', 1)
            with self.assertRaisesRegex(ValueError, 'same deck and stake'):
                data.split_episodes(episodes, [modified])
            tape(paths[0], self.view, 'SEED0000', action=['Discard', [0]])
            with self.assertRaisesRegex(ValueError, 'changed after manifest'):
                list(data.batches(episodes, 2))


class BehaviorCloneTrainingTests(PublicFixture, unittest.TestCase):
    # Inherit the disposable public fixture, not any historical training tapes.
    def training_batch(self):
        play = data.decision(dict(view=self.view, action=['PlayHand', [0, 2]]))
        discard = data.decision(dict(view=self.view, action=['Discard', [1]]))
        shop = deepcopy(self.view)
        shop.update(state='SHOP', hand=[], money=10)
        shop['round']['reroll_cost'] = 5
        control = data.decision(dict(view=shop, action=['NextRound']))
        return [play, play, discard, control]

    def test_hard_ce_trains_encoder_gate_and_every_action_head(self):
        model = fresh_model(BC_SPEC, head_kind=BC_HEAD)
        self.assertFalse(hasattr(model, 'order_head'))
        batch = self.training_batch()
        initial = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.)
        for _ in range(3):
            loss, _ = bc.train_batch(model, optimizer, batch)
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
        for prefix in ('attn.0.self_attn', 'head.', 'discard_head.', 'other_head.', 'family_gate.'):
            changed = any(not torch.equal(initial[name], p) for name, p in model.named_parameters()
                          if name.startswith(prefix))
            self.assertTrue(changed, prefix)
        loss, logits = bc.hard_action_loss(model, batch)
        expected = torch.stack([-x.log_softmax(0)[sample.target] for x, sample in zip(logits, batch)]).mean()
        torch.testing.assert_close(loss, expected)

    def test_optimizer_roundtrip_preserves_next_update_without_pickle(self):
        model = fresh_model(BC_SPEC, head_kind=BC_HEAD)
        batch = self.training_batch()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.)
        for _ in range(2):
            bc.train_batch(model, optimizer, batch)
        cloned = restore(dump(model))
        cloned_optimizer = torch.optim.AdamW(cloned.parameters(), lr=1e-3, weight_decay=0.)
        with TemporaryDirectory() as tmp:
            name, digest = bc.save_optimizer(optimizer, Path(tmp), 1)
            bc.load_optimizer(cloned_optimizer, Path(tmp)/name, digest)
            old_state, restored_state = optimizer.state_dict(), cloned_optimizer.state_dict()
            self.assertEqual(old_state['param_groups'], restored_state['param_groups'])
            for index, values in old_state['state'].items():
                for key, value in values.items():
                    torch.testing.assert_close(value, restored_state['state'][index][key], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                bc.load_optimizer(cloned_optimizer, Path(tmp)/name, '0'*64)
        bc.train_batch(model, optimizer, batch)
        bc.train_batch(cloned, cloned_optimizer, batch)
        for a, b in zip(model.parameters(), cloned.parameters()):
            # Flat-vector restore changes tensor alignment. Tiny FP32 attention
            # key-bias gradients can be amplified by Adam's epsilon; moments
            # above must still roundtrip bitwise, and predictions remain close.
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
        _, original_logits = bc.hard_action_loss(model, batch)
        _, restored_logits = bc.hard_action_loss(cloned, batch)
        for original, restored in zip(original_logits, restored_logits):
            torch.testing.assert_close(original, restored, rtol=1e-6, atol=1e-6)

    def test_cli_resume_checks_manifest_before_model_restore(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = root/'train.jsonl.gz'
            validation = root/'validation.jsonl.gz'
            tape(training, self.view, 'TRAIN001', action=['PlayHand', [0, 2]])
            tape(validation, self.view, 'VALID001', action=['Discard', [1]])
            argv = ['--train', str(training), '--validation', str(validation),
                    '--output', str(root/'output'), '--epochs', '1', '--batch-size', '2']
            bc.train(bc.parser().parse_args(argv))
            cp = bc.read_json(root/'output/latest.json')
            self.assertEqual((cp['games'], cp['wins'], cp['behavior_clone']['epochs']), (0, 0, 1))
            self.assertEqual(cp['behavior_clone']['train_seeds'], ['TRAIN001'])
            self.assertEqual(cp['behavior_clone']['validation_seeds'], ['VALID001'])
            self.assertTrue((root/'output/best-bc.json').is_file())
            with self.assertRaisesRegex(ValueError, 'output already exists'):
                bc.train(bc.parser().parse_args(argv))
            argv[argv.index('--epochs')+1] = '2'
            bc.train(bc.parser().parse_args(argv+['--resume']))
            cp = bc.read_json(root/'output/latest.json')
            self.assertEqual(cp['behavior_clone']['epochs'], 2)
            tape(training, self.view, 'TRAIN001', action=['Discard', [1]])
            with patch.object(bc, 'restore', side_effect=AssertionError('must not restore mismatched data')):
                with self.assertRaisesRegex(ValueError, 'exactly the same data'):
                    bc.train(bc.parser().parse_args(argv+['--resume']))


if __name__ == '__main__':
    unittest.main()
