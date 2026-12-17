"""End-to-end tests for safe local reuse. All volumes are small and synthetic."""
import unittest
from pathlib import Path
import tempfile
import json
import runpy
import itertools
from collections import Counter
import numpy as np
import zarr
import tifffile

tool=Path(__file__).resolve().parents[1]/'tool'
api=runpy.run_path(str(tool/'render.py'))


class Recovery(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d=Path(self.temp.name)
        self.scan=self.d/'ct.zarr'
        self.s=zarr.open_array(str(self.scan),mode='w',shape=(10,10,10),chunks=(5,5,5),
                               dtype='f4',fill_value=0,compressor=None)
        self.s[0:5,0:5,0:5]=np.full((5,5,5),4,dtype='f4')
        self.surface=self.d/'test.npz'
        y,x=np.indices((6,6),dtype='d')
        point=np.stack((x,y,np.full_like(y,4.5)),-1)
        n=np.zeros_like(point)
        n[...,2]=1
        np.savez(self.surface,xyz=point,normal=n)
        self.invoke('old')

    def invoke(self,name,old=None,extra=()):
        args=['extract','--ct',str(self.scan),'--surface',str(self.surface),'--storage','mirror',
              '--out',str(self.d/name),'--window','0','0','6','6','--offsets','0','--tile','3']
        if old:args+=['--refresh',str(self.d/old)]
        return api['extract'](api['parser']().parse_args(args+list(extra)))

    def test_exact_matching_with_joint_counts(self):
        keys=list(itertools.product(range(2),repeat=3))
        rng=np.random.default_rng(42)
        for t in range(50):
            needs=rng.uniform(size=(100,len(keys)))<.27
            blocked=rng.random(100)<.1
            counts=needs.sum(1)
            rays={k:np.flatnonzero(needs[:,i]) for i,k in enumerate(keys)}
            ledger={k:dict(alone=int(((counts==1)&~blocked&needs[:,i]).sum())) for i,k in enumerate(keys)}
            joint=api['P']['joint_counts'](rays,counts,blocked)
            result=api['P']['best_pair'](ledger,joint)
            opt={}
            for i,j in itertools.combinations(range(len(keys)),2):
                new=needs.copy();new[:,[i,j]]=False
                opt[(keys[i],keys[j])]=int((~blocked&(counts>0)&~new.any(1)).sum())
            self.assertEqual(result['keys'],min(opt,key=lambda k:(-opt[k],k)))
            self.assertEqual(result['alone_plus_joint'],max(opt.values()))

    def test_refresh_materializes_new_output(self):
        self.s[5:10,0:5,0:5]=np.full((5,5,5),8,dtype='f4')
        before=self.d/'old'
        new=self.invoke('new','old')
        old=zarr.open_group(str(before),mode='r')
        self.assertEqual(old['complete'][:].sum(),0)
        self.assertEqual(new['counts']['complete_profiles'],25)
        self.invoke('full')
        x=zarr.open_group(str(self.d/'new'),mode='r')
        y=zarr.open_group(str(self.d/'full'),mode='r')
        for k in ('0','reason','support','complete'):
            np.testing.assert_array_equal(x[k][:],y[k][:])
        for k in ('joint.csv','repair.csv'):
            self.assertEqual((self.d/'new'/k).read_bytes(),(self.d/'full'/k).read_bytes())
        self.assertTrue((x['0'][0,:5,:5]==6).all())

    def test_settings_and_tamper(self):
        with self.assertRaises(FileExistsError):self.invoke('old')
        with self.assertRaisesRegex(ValueError,'configuration'):
            self.invoke('invalid','old',['--zero-missing'])
        self.assertFalse((self.d/'invalid').exists())
        old=zarr.open_group(str(self.d/'old'),mode='r+')
        old['support'][0,0,0]=.75
        with self.assertRaisesRegex(ValueError,'cached data'):
            self.invoke('bad','old')
        self.assertFalse((self.d/'bad').exists())

    def test_geometry_and_optional_mask(self):
        folder=self.d/'field.tifxyz';folder.mkdir()
        (folder/'meta.json').write_text(json.dumps({'scale':[.5,.5]}))
        v,u=np.indices((6,6))
        for axis,a in zip('xyz',(u,v,u+v)):
            tifffile.imwrite(folder/(axis+'.tif'),a.astype('f4'))
        mask=np.ones((12,12),'u1')
        mask[6,6]=0
        tifffile.imwrite(folder/'mask.tif',mask)
        x,s=api['P']['mesh_files'](folder)
        self.assertTrue(np.all(x[0,0]==0))
        self.assertTrue(np.isnan(x[3,3]).all())
        self.assertEqual(np.isnan(x).sum(),3)
        tifffile.imwrite(folder/'mask.tif',mask[:11,:])
        with self.assertRaises(ValueError):api['P']['mesh_files'](folder)

if __name__=='__main__':unittest.main()

