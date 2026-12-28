"""Summarise results/pilot_valtest.csv: one row per method, columns per split (mAP50 / mAP50-95);
seeds of the selected DAZE config (t4, c2, c3) are aggregated as mean +- std.
  python summarize_pilot.py ../results/pilot_valtest.csv
"""
import csv
import statistics as st
import sys
from collections import OrderedDict

rows = list(csv.DictReader(open(sys.argv[1])))
res = OrderedDict()
for r in rows:
    res.setdefault(r["tag"], {})[r["split"]] = (float(r["mAP50"]), float(r["mAP50-95"]))
splits = ["VD-Night-Val", "VD-Night-Test", "VD-Dark-Alt"]
print(f"{'method':28s}" + "".join(f"{s:>22s}" for s in splits))
for tag, d in res.items():
    print(f"{tag:28s}" + "".join(f"{d[s][0]:>12.2f} /{d[s][1]:>6.2f}  " if s in d else f"{'-':>22s}" for s in splits))
seeds = [t for t in ("t4_lam10_lvl04", "c2_t4_s1", "c3_t4_s2") if t in res]
if len(seeds) > 1:
    line = f"{'t4 mean+-std (n=%d)' % len(seeds):28s}"
    for s in splits:
        v50 = [res[t][s][0] for t in seeds if s in res[t]]
        v = [res[t][s][1] for t in seeds if s in res[t]]
        line += f"  {st.mean(v50):5.2f}+-{st.stdev(v50):4.2f}/{st.mean(v):5.2f}"
    print(line)
