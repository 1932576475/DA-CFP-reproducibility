from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,load,sequence_scores_numpy

class DataContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a,cls.rows=load()
    def test_zero_error(self):
        np.testing.assert_array_equal(sequence_scores_numpy(self.a['y'],self.a),np.zeros((len(self.rows),4)))
    def test_split_disjoint(self):
        groups=[{r['vessel_id'] for r in self.rows if r['role']==role} for role in ['train','validation','test']]
        self.assertTrue(all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1,3)))
    def test_no_padded_labels(self):
        b={k:v.copy() for k,v in self.a.items()};b['y'][~b['valid']]=1e6
        np.testing.assert_allclose(sequence_scores_numpy(self.a['ba'],self.a),sequence_scores_numpy(self.a['ba'],b),rtol=0,atol=0)
    def test_relative_queries(self):
        self.assertTrue((self.a['h'][self.a['valid']]>10).all())
        self.assertTrue((self.a['h'][self.a['valid']]<=180).all())

class ModelContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:import torch
        except ImportError:raise unittest.SkipTest('Install requirements-model.txt for neural-model tests')
        cls.torch=torch;torch.set_num_threads(1)
        from da_cfp.runtime import make_model,load_weights,tensorize,pick
        a,_=load();cls.b=pick(tensorize(a),np.arange(2));cls.axis=load_weights(make_model(),ROOT/'checkpoints/DA-CFP.npz');cls.axis.eval()
        cls.shared=load_weights(make_model(True),ROOT/'checkpoints/Shared-Gate.npz');cls.shared.eval()
    def test_fixed_kernels(self):
        for conv in self.axis.ais.conv:
            self.assertFalse(conv.decay.requires_grad)
            self.assertTrue(self.torch.equal(conv.decay,self.torch.zeros_like(conv.decay)))
    def test_targets_never_model_input(self):
        with self.torch.no_grad():
            p=self.axis(self.b)[0];changed=dict(self.b,y=self.b['y']+123.)
            self.assertTrue(self.torch.equal(p,self.axis(changed)[0]))
    def test_query_permutation_equivariance(self):
        b=dict(self.b)
        for k in ['h','ba','bv']:b[k]=self.b[k].flip(1)
        with self.torch.no_grad():
            self.torch.testing.assert_close(self.axis(b)[0],self.axis(self.b)[0].flip(1),rtol=0,atol=1e-4)
    def test_shared_weights(self):
        with self.torch.no_grad():w=self.shared(self.b,return_weight=True)[3]
        self.assertTrue(self.torch.equal(w[...,0],w[...,1]))

if __name__=='__main__':unittest.main()
