"""Replay a real 100 s historical registration support window, no interpolation."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,write_csv

def main():
    with np.load(ROOT/'data/registration_window.npz',allow_pickle=False) as f:b={k:f[k] for k in f.files}
    at=b['ais_time_relative_anchor_s'];vt=b['video_time_relative_anchor_s']
    assert len(at)>=3 and np.all((at>=-100)&(at<=0))
    assert np.all(vt<=at) and np.all(at-vt<=2.)
    offset=(b['video_position_m']-b['ais_position_m']).mean(0)
    np.testing.assert_allclose(offset,b['expected_offset_m'],atol=1e-9,rtol=0)
    registered=b['video_position_m']-offset
    rows=[dict(pair=i+1,ais_time_relative_anchor_s=float(at[i]),video_time_relative_anchor_s=float(vt[i]),before_m=float(np.linalg.norm(b['video_position_m'][i]-b['ais_position_m'][i])),after_m=float(np.linalg.norm(registered[i]-b['ais_position_m'][i]))) for i in range(len(at))]
    write_csv(ROOT/'outputs/registration/support_pairs.csv',rows)
    print(json.dumps(dict(status='PASS',n_historical_pairs=len(at),offset_m=offset.tolist(),scope='Historical support-window calculation check, not held-out registration effectiveness'),indent=2))

if __name__=='__main__':main()
