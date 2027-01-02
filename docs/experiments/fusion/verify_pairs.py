"""Recompute the equal-fusion results from the 20 printed score pairs."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

metrics = ['acc','nmi','ari','pur']
datasets = ['HAR','MHEALTH','PAMAP2','WISDM']
expected = {(d,s) for d in datasets for s in range(42,47)}
pairs = {}
with Path(__file__).with_name('P2_paired_fusion.csv').open() as stream:
    for row in csv.DictReader(stream):
        key = (row['dataset'], int(row['seed']))
        if key in pairs or key not in expected:
            raise ValueError(key)
        pairs[key] = {}
        for m in metrics:
            x,y = (float(row[p+m]) for p in ['lstm_', 'fusion_050_'])
            delta = round(y-x,8)
            if not all(-1*(m=='ari') <= val <= 1 for val in (x,y)):
                raise ValueError((key,m))
            if not math.isclose(delta,float(row['fusion_minus_lstm_'+m]),abs_tol=1e-8):
                raise ValueError((key,m,'difference'))
            pairs[key][m] = delta
if set(pairs) != expected:
    raise ValueError(expected-set(pairs))
for ds in datasets + ['All']:
    for m in metrics:
        diffs = [p[m] for (name,_),p in pairs.items() if ds in (name,'All')]
        print(f'{ds:8} {m:3}  mean={mean(diffs):+.6f}  SD={stdev(diffs):.6f}  wins={sum(v>0 for v in diffs)}/{len(diffs)}')
