"""Portable, no-pickle feature loading and original nested ship roles."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CUTOFFS = (0, 10, 30, 60, 120, 240)
METRICS = ('ADE', 'FDE', 'along_MAE', 'cross_MAE')

def load(root=ROOT):
    with np.load(root/'data/paired_features.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    with (root/'data/samples.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        r['cutoff_s']=int(r['cutoff_s']);r['fold']=int(r['fold'])
    assert len(rows)==len(arrays['xa'])
    return arrays,rows

def select_rows(rows,role):
    return np.array([i for i,r in enumerate(rows) if r['role']==role],dtype=int)

def write_csv(path,rows,columns=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Empty result set')
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns or list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarise(records):
    """Query mean (already per sequence), then decision mean per ship, ship mean."""
    output=[]
    for model in sorted(set(r['model'] for r in records)):
        for cut in CUTOFFS:
            q=[r for r in records if r['model']==model and int(r['cutoff_s'])==cut]
            if not q:continue
            ships=sorted(set(r['vessel_id'] for r in q))
            values={k:float(np.mean([np.mean([float(r[k]) for r in q if r['vessel_id']==s]) for s in ships])) for k in METRICS}
            output.append(dict(model=model,cutoff_s=cut,n_vessels=len(ships),n_sequences=len(q),**values))
    return output

def sequence_scores_numpy(pred,b):
    """Same fixed-scene metric as the paper; label padding never contributes."""
    pred=np.asarray(pred,dtype=np.float32);y=b['y'].astype(np.float32)
    err=(pred-y)@b['rot'].astype(np.float32).transpose(0,2,1)
    err=err*np.stack([b['east_scale'],np.ones(len(err),dtype=np.float32)],axis=-1)[:,None]
    norm=np.linalg.norm(err,axis=-1);valid=b['valid'];count=valid.sum(1)
    ade=(norm*valid).sum(1)/count
    fde=norm[np.arange(len(err)),count-1]
    ax=(np.abs(err@b['rot'].astype(np.float32))*valid[...,None]).sum(1)/count[:,None]
    return np.column_stack([ade,fde,ax])

def records_from_scores(scores,rows,model):
    return [dict(model=model,**r,**{k:float(v) for k,v in zip(METRICS,s)}) for r,s in zip(rows,scores)]
