"""Run the scalar oracle on the compiled path and verify joint block counts."""
import unittest
from pathlib import Path
import runpy
import numpy as np
from collections import Counter

HERE=Path(__file__).resolve().parent
TOOL=HERE.parent/'tool'
built=(TOOL/'native_build.json').exists()
oracle=runpy.run_path(str(HERE/'test_profiles.py'))
native=runpy.run_path(str(TOOL/'native.py'))
oracle['TestProfiles'].compare.__globals__['sample']=native['sample']


@unittest.skipUnless(built,'optional local build')
class Native(oracle['TestProfiles']):
    def test_tifxyz(self):
        rng=np.random.default_rng(70)
        for s in (.05,.5,1.,2.,.13):
            grid=rng.uniform(0,200,(15,21,3))
            grid[7,8]=np.nan
            grid[5,3]=0
            grid[10,7]=-1
            for yx in ((0,0),(1,3),(15,10)):
                args=grid,yx,(34,38),(s,s)
                for a,b in zip(native['surface'](*args),oracle['profiles']['surface'](*args)):
                    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12,equal_nan=True)

    def test_single_block_and_repeated_depth(self):
        vox=np.arange(20**3,dtype=np.uint8).reshape((20,)*3)
        p=np.array([[[5.,5.,4.],[5.,5.,13.],[5.,5.,10.]]])
        n=np.zeros_like(p)
        n[...,2]=1.
        self.compare(vox,(10,10,10),{(1,0,0)},p,n,[0.,-2.,1.,0.,4.])

    def test_float64_sentinel_before_cast(self):
        data=np.ones((4,4,4),dtype='f8')
        data[1,2,1]=1e-50
        data[1,2,2]=0.
        p=np.array([[[1.,2.,1.],[2.,2.,1.]]])
        n=np.zeros_like(p)
        n[:,:,2]=1.
        vol=oracle['Volume'].from_array(data,(4,4,4),zero_missing=True)
        args=(vol,p,n,[0.])
        ref=native['reference'](*args)
        result=native['sample'](*args)
        np.testing.assert_array_equal(result['reason'],[[[0,16]]])
        np.testing.assert_array_equal(result['ct'],ref['ct'])

    def test_many_edges(self):
        rng=np.random.default_rng(4130)
        for i in range(24):
            shape=(19,15,14)
            vox=rng.integers(0,256,shape,dtype='u1')
            if i%3==0:
                vox=vox.astype('f')
                vox[2,3]=np.nan
                vox[3,3]=np.inf
            holes=[tuple(map(int,v)) for v in np.argwhere(rng.random((4,4,4))<.32)]
            vol=oracle['Volume'].from_array(vox,(5,4,4),unavailable=holes,cache_mib=0,zero_missing=i%2==0)
            p=rng.uniform(-1,(15,16,20),(11,19,3))
            p[::3]=p[::3].round()
            n=rng.normal(size=p.shape)
            n/=np.linalg.norm(n,axis=2,keepdims=True)
            params=(vol,p,n,np.array([-3,-1.7,-.5,0,.2,2,4,4]))
            ref,got=native['reference'](*params),native['sample'](*params)
            for k in ('repair','paired'):
                self.assertEqual(ref[k],got[k])
            np.testing.assert_array_equal(ref['reason'],got['reason'])
            for k,tol in [('ct',3e-5),('support',1e-6)]:
                np.testing.assert_allclose(ref[k],got[k],rtol=0,atol=tol,equal_nan=True)


if __name__=='__main__':
    unittest.main()

