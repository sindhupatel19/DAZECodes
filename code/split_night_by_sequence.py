"""Split VD-Night-Real into validation / test halves by video sequence (no sequence in both halves).

VisDrone image names start with the sequence id (e.g. 9999938_00000_d_0000436 -> 9999938). Sequences are
sorted by size and assigned greedily to the smaller half, giving two halves of similar image count.
Writes splits/VD-Night-Val and splits/VD-Night-Test lists; build them with make_splits.py --from-list.
"""
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lst = [Path(p) for p in (ROOT / "splits" / "VD-Night-Real" / "night_list_verified.txt").read_text().split()]
seqs = defaultdict(list)
for p in lst:
    seqs[p.stem.split("_")[0]].append(p)
val, test = [], []
for sid, ims in sorted(seqs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    (val if len(val) <= len(test) else test).extend(ims)
for name, items in (("VD-Night-Val", val), ("VD-Night-Test", test)):
    d = ROOT / "splits" / name; d.mkdir(parents=True, exist_ok=True)
    (d / "list.txt").write_text("\n".join(str(p) for p in items))
    print(name, len(items), "images,", len({p.stem.split('_')[0] for p in items}), "sequences")
print("total sequences", len(seqs))
