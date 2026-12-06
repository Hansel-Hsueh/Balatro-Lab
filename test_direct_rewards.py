import unittest
from lab_experiment import Bill, DEFAULT, TRAIN_DEFAULT, LEGACY_REWARD_DEFAULT, config

LEGACY = TRAIN_DEFAULT|LEGACY_REWARD_DEFAULT


def view(chips,state='SELECTING_HAND',kind='SMALL',target=300,round_no=1,discards=0,ante=1):
    return {'blinds':{'x':{'status':'CURRENT','type':kind,'score':target}},'ante_num':ante,'round_num':round_no,'state':state,'round':{'chips':chips,'discards_left':discards}}


class DirectRewards(unittest.TestCase):
    def test_two_hands_and_cash_out(self):
        bill=Bill(LEGACY)
        self.assertAlmostEqual(bill(view(0),'play',view(180)),.18)
        self.assertAlmostEqual(bill(view(180),'play',view(680,'ROUND_EVAL')),1.12)
        self.assertEqual(bill(view(680,'ROUND_EVAL'),'cash_out',view(0,'SHOP')),0)
        self.assertEqual((bill.clears,bill.chips,bill.progress),(1,680,1.));self.assertAlmostEqual(sum(bill.parts),1.3)

    def test_high_water_loss_and_skip(self):
        b=Bill(LEGACY);self.assertAlmostEqual(b(view(0),'play',view(150)),.15)
        self.assertEqual(b(view(150),'play',view(50)),0);self.assertEqual(b(view(50),'play',view(150)),0)
        self.assertEqual(b(view(150),'discard',view(150)),0);self.assertAlmostEqual(b(view(150),'play',view(180,'GAME_OVER')),.03)
        self.assertEqual(b(view(0,'BLIND_SELECT'),'skip',view(0,'BLIND_SELECT')),0);self.assertEqual(b.clears,0)

    def test_new_blind_new_budget(self):
        b=Bill(LEGACY|dict(small=.25,big=1,boss=3))
        for i,(kind,val,target) in enumerate([('SMALL',.25,300),('BIG',1,450),('BOSS',3,600)]):
            start=view(0,kind=kind,target=target,round_no=i+1);end=view(target*3,'ROUND_EVAL',kind,target,i+1)
            self.assertAlmostEqual(b(start,'play',end),val+.3);self.assertEqual(b(start,'play',end),0)
        self.assertEqual(b.counts,[1,1,1]);self.assertEqual(b.progress,3.);self.assertAlmostEqual(b.parts[3],.9)

    def test_zero_coefficient_or_invalid_target(self):
        self.assertEqual(Bill(LEGACY|dict(blind_progress=0))(view(0),'play',view(900,'ROUND_EVAL')),1.)
        for target in [None,0,-1,float('inf')]:self.assertEqual(Bill(LEGACY)(view(0,target=target),'play',view(100)),0.)

    def test_unused_discards_only_charged_once_at_defeat(self):
        b=Bill(LEGACY|dict(loss_discard_penalty=.05))
        self.assertEqual(b(view(0,discards=3),'discard',view(0,discards=2)),0.)
        self.assertEqual(b(view(0,discards=2),'play',view(0,discards=2)),0.)
        p=view(0,discards=2);n=view(30,'GAME_OVER',discards=2)|{'won':True}
        self.assertAlmostEqual(b(p,'play',n),-.07)
        self.assertEqual(b(p,'play',n),0.)
        self.assertEqual((b.loss_discards,b.parts[4]),(2,-.1))
        self.assertAlmostEqual(sum(b.parts),-.07)
        for state in ('ROUND_EVAL','SHOP'):
            w=Bill(LEGACY|dict(loss_discard_penalty=.05))
            self.assertAlmostEqual(w(view(0,discards=2),'play',view(300,state,discards=2)),1.3)
            self.assertIsNone(w.loss_discards)
        z=Bill(LEGACY|dict(loss_discard_penalty=.05))
        self.assertEqual(z(view(0),'play',view(0,'GAME_OVER')),0.)
        self.assertEqual(z.loss_discards,0)

    def test_real_defeat_retains_final_discard_count(self):
        from jackdaw.core import Game
        from jackdaw.engine.actions import SelectBlind, Discard, PlayHand
        from player_observation import project
        g=Game.new('b_black',1,'HSU5VBJG');g.step(SelectBlind());g.step(Discard((0,)))
        bills=[Bill(cfg|dict(loss_discard_penalty=.05)) for cfg in (LEGACY,DEFAULT)]
        for _ in range(3):
            p=project(g.player_view(0));g.step(PlayHand((0,)));n=project(g.player_view(0))
            for b in bills:b(p,'play',n)
        self.assertEqual(n['state'],'GAME_OVER')
        for b in bills:self.assertEqual((b.loss_discards,b.parts[4]),(2,-.1))

    def test_penalty_settings_legacy_default_and_validation(self):
        self.assertEqual(config({k:v for k,v in LEGACY.items() if k!='loss_discard_penalty'}),LEGACY)
        for bad in (-.05,21,True,float('nan')):
            with self.assertRaises(ValueError):config(LEGACY|{'loss_discard_penalty':bad})

    def test_old_budget_migration_preserves_other_settings(self):
        old={k:v for k,v in LEGACY.items() if k!='blind_progress'}|dict(small=.5,rate=.005,opening_assist=True)
        for chips,cap in [(.05,.3),(0,0)]:self.assertEqual(config(old|dict(chips1000=chips)),old|dict(blind_progress=cap))


class AnteBudgets(unittest.TestCase):
    def test_progress_and_clear_draw_from_one_budget(self):
        def big(chips,state='SELECTING_HAND'):
            return view(chips,state,'BIG',450,2,discards=2)
        for lost in (False,True):
            b=Bill(DEFAULT)
            self.assertAlmostEqual(b(big(0),'play',big(270)),.03)
            self.assertEqual(b(big(270),'play',big(240)),0.)
            self.assertEqual(b(big(240),'play',big(270)),0.)
            self.assertEqual(b(big(270),'discard',big(300)),0.)
            if lost:
                self.assertEqual(b(big(270),'play',big(270,'GAME_OVER')),0.)
                self.assertEqual(b.loss_discards,2)
                self.assertAlmostEqual(sum(b.parts),.03)
            else:
                self.assertAlmostEqual(b(big(270),'play',big(680,'ROUND_EVAL')),.17)
                self.assertEqual(b(big(270),'play',big(680,'ROUND_EVAL')),0.)
                self.assertAlmostEqual(sum(b.parts),.2)
                self.assertAlmostEqual(b.parts[3],.05)
                self.assertAlmostEqual(b.parts[1],.15)

    def test_discard_penalty_is_separate_and_only_charged_once_on_defeat(self):
        cfg=config(DEFAULT|dict(loss_discard_penalty=.05))
        b=Bill(cfg)
        self.assertEqual(b(view(0,'BLIND_SELECT'),'skip',view(0,'BLIND_SELECT')),0.)
        self.assertEqual(b(view(0,discards=3),'discard',view(0,discards=2)),0.)
        self.assertAlmostEqual(b(view(0,discards=2),'play',view(300,'ROUND_EVAL',discards=2)),.1)
        self.assertIsNone(b.loss_discards)
        p=view(0,kind='BIG',round_no=2,discards=3)
        n=view(180,'GAME_OVER',kind='BIG',round_no=2,discards=2)|dict(won=True)
        self.assertAlmostEqual(b(p,'play',n),.03-.1)
        self.assertEqual(b(p,'play',n),0.)
        self.assertEqual((b.loss_discards,b.parts[4],b.parts[5]),(2,-.1,0.))
        self.assertAlmostEqual(sum(b.parts),.03)

    def test_skip_and_repeated_ante_never_pay_extra(self):
        rows=[[0,.2,0],[0,.6,0]]+[[0,0,0] for _ in range(6)]
        b=Bill(config(DEFAULT|dict(ante_rewards=rows)))
        self.assertEqual(b(view(0,'BLIND_SELECT'),'skip',view(0,'BLIND_SELECT')),0)
        for ante, round_no, expected in ((1,2,.2),(2,3,.6),(1,4,0),(2,5,0),(0,6,0),(3,7,0)):
            with self.subTest(ante=ante,round_no=round_no):
                p=view(0,kind='BIG',ante=ante,round_no=round_no)
                n=view(900,'ROUND_EVAL',kind='BIG',ante=ante,round_no=round_no)
                self.assertAlmostEqual(b(p,'play',n),expected)
        self.assertAlmostEqual(sum(b.parts),.8)
        self.assertEqual(b.clears,6)  # accounting does not change results or end an episode

    def test_win_settles_total_once_after_last_blind_and_skips(self):
        rows=[[.1,.2,.3]]+[[0,0,0] for _ in range(6)]+[[0,0,.4]]
        cfg=config(DEFAULT|dict(win_total=2.,ante_rewards=rows,loss_discard_penalty=.1))
        for skipped in (False,True):
            b=Bill(cfg)
            b(view(0,kind='BOSS',round_no=3),'play',view(300,'ROUND_EVAL','BOSS',round_no=3,ante=2))
            if not skipped:
                b(view(0,kind='BIG',round_no=2),'play',view(300,'ROUND_EVAL','BIG',round_no=2))
            self.assertEqual(b.parts[5],0.)
            p=view(0,kind='BOSS',ante=8,round_no=24)
            n=view(300,'ROUND_EVAL','BOSS',round_no=24,ante=9,discards=2)|dict(won=True,blinds={'x':dict(type='BOSS',status='DEFEATED')})
            b(p,'play',n)
            self.assertIsNone(b.loss_discards)
            self.assertEqual(b.parts[4],0.)
            self.assertAlmostEqual(b.parts[5],1.3 if skipped else 1.1)
            self.assertAlmostEqual(sum(b.parts),2.)
            self.assertEqual(b(p,'play',n),0.)

    def test_unproven_final_win_does_not_unlock_last_quota_or_reserve(self):
        cfg=DEFAULT|dict(win_total=2,ante_rewards=[[0,0,0] for _ in range(7)]+[[0,0,.4]])
        p=view(0,kind='BOSS',ante=8)
        for state,status,won,ante,score in [('GAME_OVER','DEFEATED',True,9,180),('ROUND_EVAL','CURRENT',True,9,180),
                                            ('ROUND_EVAL','DEFEATED',True,9,180),('ROUND_EVAL','DEFEATED',True,8,180)]:
            b=Bill(cfg)
            n=view(score,state,'BOSS',ante=ante,discards=2)|dict(won=won,blinds={'x':dict(type='BOSS',status=status)})
            self.assertAlmostEqual(b(p,'play',n),.06)
            self.assertEqual((b.clears,b.parts[4],b.parts[5]),(0,0,0))

    def test_mr_bones_true_win_also_earns_final_settlement(self):
        b=Bill(DEFAULT|dict(win_total=2,ante_rewards=[[0,0,0] for _ in range(7)]+[[0,0,.4]]))
        p=view(0,kind='BOSS',ante=8)|dict(jokers=[{'key':'j_mr_bones'}])
        n=view(90,'ROUND_EVAL','BOSS',ante=9)|dict(won=True,blinds={'x':dict(type='BOSS',status='DEFEATED')},jokers=[])
        self.assertAlmostEqual(b(p,'play',n),2.)
        self.assertAlmostEqual(b.parts[3],.03)
        self.assertAlmostEqual(b.parts[2],.37)
        self.assertAlmostEqual(b.parts[5],1.6)

    def test_configuration_validation(self):
        rows=[[.1,.2,0]]+[[0,0,0] for _ in range(7)]
        c=DEFAULT|dict(win_total=.3,ante_rewards=rows)
        saved=config(c)
        self.assertEqual(saved,c)
        self.assertIsNot(saved['ante_rewards'][0],rows[0])
        self.assertEqual(config({k:v for k,v in c.items() if k!='loss_discard_penalty'}),saved)
        for override in (dict(win_total=.299999),dict(win_total=float('inf')),dict(win_total=True),
                         dict(chip_share=1.01),dict(chip_share=float('nan')),dict(ante_rewards=rows[:7]),
                         dict(ante_rewards=[[.1,.2,-.1]]+rows[1:]),dict(ante_rewards=[[.1,True,0]]+rows[1:]),
                         dict(ante_rewards=[[.1,.2,float('inf')]]+rows[1:]),dict(goal=1),
                         *(dict(loss_discard_penalty=x) for x in (-.05,21,True,float('nan')))):
            with self.subTest(override=override),self.assertRaises(ValueError):config(c|override)
        zero=config(c|dict(win_total=0,ante_rewards=[[0,0,0] for _ in range(8)],chip_share=1))
        self.assertEqual(Bill(zero)(view(0),'play',view(300,'ROUND_EVAL')),0)
        self.assertEqual(Bill(c|dict(chip_share=0))(view(0),'play',view(299)),0)
