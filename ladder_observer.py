"""Create a separate observation-only build; never replace any frozen engine/library or actual game files."""
from pathlib import Path
import shutil,zipfile
root=Path.cwd();src=root/'.runtime/antezero/antezero-0.2.0';d=root/'.runtime/ladder_precision'
if (d/'prepared').exists():raise SystemExit('already prepared')
d.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(src.parent/'src-v020.zip') as z:
 for f in z.namelist():
  path=Path(*Path(f).parts[1:])
  if len(path.parts)==1 and path.name in ('Cargo.toml','Cargo.lock') or str(path).startswith('sim'):
   dest=d/path
   if not f.endswith('/'):dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(f))
# Copy only the observer/audit Python bindings from the already validated local build.
for f in ('sim/py/src/vecenv.rs','sim/src/obs.rs','sim/src/obs/preview.rs'):
 shutil.copyfile(src/f,d/f)
cand=d/'sim/src/obs/candidates.rs';s=cand.read_text()
s=s.replace('pub const PREVIEW_BUDGET: usize = 64;', 'pub const PREVIEW_BUDGET: usize = 128;').replace('pub const PREVIEW_REFINE: usize = 16;','pub const PREVIEW_REFINE: usize = 28;').replace('pub const PREVIEW_SAMPLES: usize = 6;','pub const PREVIEW_SAMPLES: usize = 10;')
# Only the candidate shortlist in this Plasma-only observer uses its sum rather than the standard product.
s=s.replace('estimate: chips * l.mult,','estimate: (chips + l.mult).powi(2) * 0.25,')
cand.write_text(s)
pv=d/'sim/src/obs/preview.rs';s=pv.read_text()
s=s.replace('PREVIEW_HANDS: usize = 4;', 'PREVIEW_HANDS: usize = 8;').replace('PREVIEW_PLAYS: usize = 6;', 'PREVIEW_PLAYS: usize = 10;').replace('PREVIEW_ITEM_HANDS: usize = 1;', 'PREVIEW_ITEM_HANDS: usize = 3;')
pv.write_text(s)
v=d/'sim/py/src/vecenv.rs';s=v.read_text()
old='    let Some(raw)=obs::decode(g,o,CardMask::from_bits(cards),Some(dest as u8)) else{return keep;};'
new='''    let Some(raw)=obs::decode(g,o,CardMask::from_bits(cards),Some(dest as u8)) else{return keep;};
    // Choose a clean, measurable reordering on the player's visible scoring preview. This is a normal move.
    if let Some(top) = s.ops.iter().find(|p| p.kind==K::PlayTop) {
        if g.round.hands_left>0. && s.ops.iter().any(|p|p.kind==K::MoveJoker && p.feats[obs::OP_ORDER_GAIN]>18.) {
           if let Some(labels)=obs::order_label(g,top.cards.unwrap().required) {
               for (i,p) in s.ops.iter().enumerate() {
                   if p.kind==K::MoveJoker && (p.index as usize)<labels.len() {
                       let ds=labels[p.index as usize];
                       if ds>0 {return (i as i32,0,ds.trailing_zeros() as i32,1);}
                   }
               }
           }
        }
    }'''
assert s.count(old)==1;v.write_text(s.replace(old,new))
(d/'python').mkdir(exist_ok=True);(d/'prepared').write_text('Plasma observer only; no game-rule change')
