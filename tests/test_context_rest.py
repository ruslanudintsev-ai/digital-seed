import unittest,numpy as np
from digital_seed.context_rest import make_schedule,stream,P,H
class RestTests(unittest.TestCase):
    def test_schedule_counts(self):
        a=make_schedule(1,'continuous');b=make_schedule(1,'rest_plastic')
        self.assertEqual(a[0].shape,b[0].shape)
        np.testing.assert_array_equal(a[0].sum(axis=0),b[0].sum(axis=0))
        self.assertEqual(len(a[4]),len(b[4]))
        self.assertEqual(sum(h-l for l,h in a[4]),sum(h-l for l,h in b[4]))
        self.assertEqual(np.count_nonzero(a[1]),np.count_nonzero(b[1]))
    def test_zero_state_silent(self):
        w=np.ones((H,P),np.float32);o=np.ones((P,H),np.float32);r=np.ones((H,H),np.float32)*.1
        s=stream(np.zeros((200,P),np.float32),np.zeros((200,H),np.float32),np.ones(200,np.uint8),w,o,r,np.zeros(H,np.float32),1.)
        self.assertFalse(s.any())
    def test_frozen_weights(self):
        w=np.ones((H,P),np.float32);o=np.ones((P,H),np.float32);r=np.ones((H,H),np.float32)*.1
        old=(o.copy(),r.copy());x=np.zeros((200,P),np.float32);x[:5,0]=8;x[40:45,1]=8
        stream(x,np.zeros((200,H),np.float32),np.zeros(200,np.uint8),w,o,r,np.zeros(H,np.float32),1.)
        np.testing.assert_array_equal(o,old[0]);np.testing.assert_array_equal(r,old[1])
