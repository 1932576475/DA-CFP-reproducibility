"""Verify release checksums, causal masks and nonoverlapping vessel roles."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,load

def main():
    a,rows=load();roles={r:{x['vessel_id'] for x in rows if x['role']==r} for r in ['train','validation','test']}
    assert all(roles.values())
    assert roles['train'].isdisjoint(roles['validation']|roles['test'])
    assert roles['validation'].isdisjoint(roles['test'])
    assert a['ma'].any(1).all() and a['mv'].any(1).all() and a['valid'].any(1).all()
    assert np.all(np.diff(a['ma'].astype(int),axis=1)>=0), 'AIS padding must be left padding'
    assert np.all(a['ma'][:,-1]), 'Last AIS slot must be valid'
    assert np.all(a['ta'][a['ma']]<=0)
    assert np.all(a['ta'][a['ma']]<=np.repeat(-np.array([r['cutoff_s'] for r in rows]),a['ma'].sum(1))+1e-6)
    assert np.all(a['delta'][:,0]>=np.array([r['cutoff_s'] for r in rows])-1e-6)
    assert np.all((a['h'][a['valid']]>10)&(a['h'][a['valid']]<=180))
    assert np.all(np.diff(a['valid'].astype(int),axis=1)<=0), 'Labels must be right-padded'
    for key,values in a.items():assert np.isfinite(values).all(),key
    manifest=ROOT/'MANIFEST.sha256'
    if manifest.exists():
        for line in manifest.read_text(encoding='utf-8').splitlines():
            expected,name=line.split('  ',1);assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    result=dict(status='PASS',vessels=len(set(r['vessel_id'] for r in rows)),samples=len(rows),role_vessels={k:len(v) for k,v in roles.items()},causal_mask_checks=True,manifest_checked=manifest.exists())
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
