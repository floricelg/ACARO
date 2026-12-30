import unittest
import numpy as np
import acaro_v2 as c

class CoreTests(unittest.TestCase):
    def test_asymmetry(self):
        np.testing.assert_allclose(c.penalty(np.array([20,30,40]),30),[50,0,10])
    def test_causal_residual_and_gap(self):
        costs=np.zeros((3,len(c.GRID))); y=np.array([50.,60.,70.]); t=np.array([0,300,900]); vm=np.zeros(3,dtype=int)
        a=c.history_adjustment(costs,y,t,vm)
        np.testing.assert_allclose(a[0],0)
        np.testing.assert_allclose(a[1],c.ALPHA*c.penalty(c.GRID,50))
        np.testing.assert_allclose(a[2],0)
        y[1:]=0
        np.testing.assert_allclose(c.history_adjustment(costs,y,t,vm),a)
    def test_switching(self):
        costs=np.ones((1,len(c.GRID)))*2; costs[0,0]=0
        a,ch=c.decide('tree',0,costs,np.zeros_like(costs),np.array([5]),np.array([0]),np.array([0]))
        self.assertEqual(a[0],100); self.assertFalse(ch[0])
    def test_static(self):
        a,ch=c.decide('static',0,np.zeros((2,len(c.GRID))),np.zeros((2,len(c.GRID))),np.zeros(2),np.array([0,300]),np.array([0,0]))
        np.testing.assert_allclose(a,100); self.assertFalse(ch.any())
        self.assertEqual(c.metrics(a,ch,np.array([20,30]))['loss_total'],75)
