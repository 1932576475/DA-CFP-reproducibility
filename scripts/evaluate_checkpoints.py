"""Replay archived held-out predictions for DA-CFP and shared gating."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,load,select_rows,records_from_scores,summarise,write_csv,METRICS
from da_cfp.runtime import make_model,load_weights,tensorize,pick,predict,scores

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'outputs/replay');args=p.parse_args()
    torch.set_num_threads(1);a,rows=load();b=tensorize(a);ix=select_rows(rows,'test');all_records=[];checks={}
    args.output.mkdir(parents=True,exist_ok=True)
    for name,shared in [('DA-CFP',False),('Shared-Gate',True)]:
        model=load_weights(make_model(shared),ROOT/f'checkpoints/{name}.npz')
        pred=predict(model,b,ix);actual=scores(pred,pick(b,ix)).numpy()
        records=records_from_scores(actual,[rows[i] for i in ix],name);all_records.extend(records)
        with (ROOT/f'reference/{name}_archived_test_sequences.csv').open(newline='',encoding='utf-8') as f:
            expected={r['sample_id']:r for r in csv.DictReader(f)}
        assert len(expected)==len(records)
        maxdiff=max(abs(r[k]-float(expected[r['sample_id']][k])) for r in records for k in METRICS)
        if maxdiff>1e-3:raise AssertionError(f'{name}: archived metric mismatch {maxdiff} m')
        checks[name]={'max_abs_archived_metric_difference_m':maxdiff,'tolerance_m':1e-3,'sequences':len(records)}
        np.savez_compressed(args.output/f'{name}_predictions.npz',prediction=pred.numpy(),valid=a['valid'][ix],sample_id=np.array([rows[i]['sample_id'] for i in ix]))
    write_csv(args.output/'per_sequence.csv',all_records);write_csv(args.output/'summary.csv',summarise(all_records))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'verification.json').write_text(json.dumps(dict(status='PASS',torch_version=torch.__version__,device='cpu',checks=checks),indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
