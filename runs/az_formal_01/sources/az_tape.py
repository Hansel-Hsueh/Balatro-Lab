"""Render the executed public action (integers in the upstream v0.2.0 OpKind layout)."""
def actioncode(row,mask,dst):
 k,_,_,_,_,required,_,idx=map(int,row)
 cards=(int(mask)|required)&0xffffffff;dst=int(dst)
 if k in (0,1,2,12,13,14,16):return {0:'select',1:'skip',2:'reroll_boss',12:'reroll',13:'end_shop',14:'cash_out',16:'skip_pack'}[k]
 if k in (3,21):return f'play {cards}'
 if k==4:return f'discard {cards}'
 if k in (5,9,15):return f"{ {5:'use',9:'buy_use',15:'pick'}[k]} {idx} {cards}"
 if k in (6,7,8,10,11):return f"{ {6:'sell_joker',7:'sell_consumable',8:'buy',10:'redeem',11:'open'}[k]} {idx}"
 if k==17:return f'move_joker {idx} {dst}'
 if k in (18,19):return f'sort {k-18}'
 if k==20:return f'move_hand {(cards & -cards).bit_length()-1} {dst}'
 raise ValueError(f'unmapped op {k}')
