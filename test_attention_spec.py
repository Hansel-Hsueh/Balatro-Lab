"""Configurable model sizes and checkpoints; everything saved in temporary experiment slots."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind
from attention_spec import AttentionSpec, DEFAULT_SPEC, MAX_CHECKPOINT_BYTES
from player_attention import LEGACY_HEAD, architecture, dump, fresh_model, parameter_count, restore
from player_actions import moves
from player_observation import project
import lab_experiment as lab
import lab_server as server


class AttentionShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g=Game.new('b_red',1,'WIDTH123');g.step(SelectBlind())
        cls.view=project(g.player_view(0));cls.moves=moves(cls.view)

    def test_counts_are_actual_and_each_layer_is_independent(self):
        for shape,count in [(DEFAULT_SPEC,54055),(AttentionSpec(1,8,32),54055),
                            (AttentionSpec(2,4,64),207111),(AttentionSpec(6,16,128),1271815)]:
            with self.subTest(shape=shape):
                m=fresh_model(shape);self.assertEqual(len(m.attn),shape.layers)
                self.assertEqual(len({l.self_attn.in_proj_weight.data_ptr() for l in m.attn}),shape.layers)
                self.assertEqual(m.attn[-1].self_attn.num_heads,shape.heads)
                self.assertEqual(m.attn[-1].linear1.out_features,2*shape.width)
                self.assertEqual(parameter_count(shape),sum(p.numel() for p in m.parameters() if p.requires_grad))
                self.assertEqual(parameter_count(shape),count)
        self.assertLess(len(json.dumps(dump(m))),MAX_CHECKPOINT_BYTES)

    def test_shape_validation(self):
        for patch_ in ({'width':33},{'width':1024},{'width':4},{'layers':0},{'layers':7},
                       {'heads':True},{'heads':0},{'heads':17},{'layers':2.0},{'width':'64'},{'other':1}):
            with self.subTest(patch_=patch_),self.assertRaises(ValueError):
                AttentionSpec.parse(DEFAULT_SPEC.to_dict()|patch_)
        for raw in ({'width':32},[],None):
            with self.assertRaises(ValueError):AttentionSpec.parse(raw)

    def test_custom_forward_gradient_and_fingerprint_even_for_same_shape_tensors(self):
        shape=AttentionSpec(2,4,64);m=fresh_model(shape);v=self.view;acts=self.moves[:12]
        scores=m(v,acts);self.assertEqual(tuple(scores.shape),(12,));self.assertEqual(scores.abs().max().item(),0)
        with torch.no_grad():m.head[-1].weight.fill_(.04)
        m(v,acts)[0].backward();self.assertTrue(all(l.self_attn.in_proj_weight.grad.abs().sum()>0 for l in m.attn))
        with torch.no_grad():
            data=dump(m);self.assertTrue(torch.equal(m(v,acts),restore(data)(v,acts)))
        other=AttentionSpec(2,8,64)
        self.assertEqual(parameter_count(shape),parameter_count(other));self.assertNotEqual(architecture(shape),architecture(other))
        with self.assertRaises(ValueError):restore(data,other)
        with self.assertRaises(ValueError):restore(data|{'spec':other.to_dict()})

    def test_legacy_default_checkpoint_layout(self):
        # Fingerprint of the single-layer checkpoint before shape metadata existed.
        old=dump(fresh_model(head_kind=LEGACY_HEAD));del old['spec']
        self.assertEqual(old['architecture'],'2797e23ceede53b08676174363545db4945d0e92712634e5096094837b0ba24b')
        self.assertEqual(dump(restore(old))['f32'],old['f32'])
        with self.assertRaises(ValueError):restore(old,AttentionSpec(1,8,32))
        with TemporaryDirectory() as tmp, patch.object(lab,'DATA',Path(tmp)):
            cp=lab.checkpoint('b_red',1);del cp['model_spec'];cp.update(network=old,games=2)
            self.assertEqual(lab.clean_checkpoint(cp)['model_spec'],DEFAULT_SPEC.to_dict())
            lab.save(lab.selection('b_red',1)/'latest.json',cp)
            self.assertEqual(lab.checkpoint('b_red',1)['model_spec'],DEFAULT_SPEC.to_dict())

    def test_save_validate_resume_fork_and_import(self):
        shape=AttentionSpec(2,4,64);other=AttentionSpec(1,8,32)
        with TemporaryDirectory() as tmp, patch.object(lab,'DATA',Path(tmp)), patch.object(server,'EXP',None):
            args=dict(back='b_red',stake=1,slot='source',config=lab.DEFAULT|dict(size=1,every=1),model_spec=shape.to_dict())
            cp=lambda slot:lab.checkpoint('b_red',1,slot)
            server.experiment_action('config',args);info=server.experiment_state('b_red',1,'source')
            self.assertEqual(info['parameters'],207111);self.assertFalse(info['model_locked'])
            lab.run('b_red',1,'source','batch',1)  # one disposable worker iteration
            first=cp('source');self.assertEqual(first['games'],1);self.assertEqual(first['network']['spec'],shape.to_dict())
            best=json.loads((lab.selection('b_red',1,'source')/'best.json').read_text(encoding='utf8'))
            self.assertEqual(best['model_spec'],shape.to_dict());self.assertEqual(len(best['validation']),1)
            server.experiment_action('import',args|dict(slot='imported',checkpoint=best))
            self.assertEqual(cp('imported')['network'],first['network']);lab.run('b_red',1,'imported','batch',1)
            self.assertEqual(cp('imported')['games'],2);self.assertEqual(cp('source'),first)
            bad=args|dict(model_spec=other.to_dict());self.assertTrue(server.experiment_state('b_red',1,'source')['model_locked'])
            with self.assertRaises(ValueError):server.experiment_action('config',bad)
            server.experiment_action('fork',bad|dict(dest='empty'))
            blank=cp('empty');self.assertEqual((blank['games'],blank['network'],blank['validation']),(0,None,[]))
            self.assertEqual(blank['model_spec'],other.to_dict());self.assertEqual(cp('source'),first)
            server.experiment_action('fork',args|dict(dest='same'));self.assertEqual(cp('same')['network'],first['network'])
            with self.assertRaises(ValueError):server.experiment_action('import',args|dict(slot='mismatch',checkpoint=best|dict(model_spec=other.to_dict())))

if __name__=='__main__':unittest.main()
