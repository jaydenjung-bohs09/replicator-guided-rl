"""Reaggregate generated results; no saved outputs or external datasets are required."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
for folder in ['application_study','cost_benefit_study']:
    base=ROOT/folder
    with np.load(base/'trajectories.npz',allow_pickle=False) as raw:
        names=raw['names'].astype(str).tolist();p=raw['p_mean'];r=raw['reward_mean'];target=raw['target']
        assert np.isfinite(p).all() and np.isfinite(r).all()
        rows=list(csv.DictReader((base/'metrics.csv').open(newline='',encoding='utf-8')))
        maximum=0.
        for row in rows:
            j=names.index(row['config']);seed=int(row['seed'])
            e=np.abs(p[j,seed,1:]-(target[j,1:] if target.ndim==2 else target[j]))
            for label,cut in [('all',0),('post',2000)]:
                maximum=max(maximum,abs(e[cut:].mean()-float(row[f'track_err_{label}'])))
                reward_key=f'avg_reward_{label}' if folder=='application_study' else f'avg_utility_{label}'
                maximum=max(maximum,abs(r[j,seed,cut:].mean()-float(row[reward_key])))
        assert maximum<1e-12,(folder,maximum)
        print(f'{folder}: {len(rows)} seed-level rows, maximum reaggregation error={maximum:.3g}')
print('Both generated raw-result audits passed.')
