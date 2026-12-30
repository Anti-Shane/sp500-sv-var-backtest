import unittest
import numpy as np
import pandas as pd
from run_nuts import validate_data, predict

class PipelineTests(unittest.TestCase):
    def test_cutoff_and_order(self):
        d = pd.DataFrame({'date':['2023-12-28','2023-12-29','2024-01-02'],
                          'log_return_pct':[.1,-.2,.3], 'split':['train','train','test']})
        tr,te=validate_data(d)
        self.assertLess(tr.date.max(),te.date.min())
        with self.assertRaises(ValueError): validate_data(d.iloc[[1,0,2]])
        d.loc[1,'split']='test'
        d.loc[2,'split']='train'
        with self.assertRaises(ValueError): validate_data(d)
    def test_forecast_determinism_and_first_step(self):
        mu=np.array([-.2,.1]); phi=np.array([.9,.8]); sigma=np.array([.2,.1]); h=np.array([0.,-.1])
        a,b=predict(mu,phi,sigma,h,3,101)
        a2,b2=predict(mu,phi,sigma,h,3,101)
        np.testing.assert_array_equal(a,a2); np.testing.assert_array_equal(b,b2)
        rng=np.random.default_rng(101)
        expected=np.exp((mu+phi*(h-mu)+sigma*rng.standard_normal(2))/2)
        np.testing.assert_allclose(a[:,0],expected)
        self.assertTrue(np.all(a>0))

if __name__=='__main__': unittest.main()
