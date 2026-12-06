import unittest
from blue_priority import DECKS, active_stake, pending, permitted

class BlueBeforePurple(unittest.TestCase):
    def test_exact_counts_and_prerequisites(self):
        p={b:{5:1} for b in DECKS};p['b_black']={2:1};p['b_painted']={4:1}
        self.assertEqual(active_stake(p),5)
        self.assertEqual(pending(p),{'b_painted','b_black'})
        self.assertTrue(permitted(p,'b_black',3))
        self.assertTrue(permitted(p,'b_painted',5))
        self.assertFalse(permitted(p,'b_black',6))
        self.assertFalse(permitted(p,'b_red',6))
        self.assertEqual(len(pending(p,6)),15)
    def test_auto_promotion_needs_all_fifteen(self):
        p={b:{5:1,6:1} for b in DECKS};p['b_nebula']={5:1}
        self.assertEqual(active_stake(p),6)
        self.assertTrue(permitted(p,'b_nebula',6));self.assertFalse(permitted(p,'b_red',7))
        p['b_nebula'][6]=1;self.assertFalse(pending(p));self.assertTrue(permitted(p,'b_red',7))
    def test_higher_or_zero_is_not_a_blue_win(self):
        p={b:{5:1} for b in DECKS};p['b_black']={5:0,6:1}
        self.assertIn('b_black',pending(p));self.assertFalse(permitted(p,'b_black',6))
if __name__=='__main__':unittest.main()
