"""One-command CPU/Numpy AIS-CV evaluation; no torch or training required."""
from pathlib import Path
import sys,argparse,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,load,select_rows,sequence_scores_numpy,records_from_scores,summarise,write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'outputs/baseline');args=p.parse_args()
    a,rows=load();ix=select_rows(rows,'test');b={k:v[ix] for k,v in a.items()}
    records=records_from_scores(sequence_scores_numpy(b['ba'],b),[rows[i] for i in ix],'AIS-CV')
    summary=summarise(records)
    write_csv(args.output/'per_sequence.csv',records);write_csv(args.output/'summary.csv',summary)
    expected=ROOT/'reference/baseline_summary.csv'
    if expected.exists():
        import csv
        with expected.open(newline='') as f:ref=list(csv.DictReader(f))
        maximum=max(abs(float(x[k])-float(y[k])) for x,y in zip(summary,ref) for k in ['ADE','FDE','along_MAE','cross_MAE'])
        assert maximum<1e-4,maximum
        print('Reference check PASS; maximum absolute metric difference:',maximum)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
