"""Optional fused CPU sampler with the same tile contract as profiles.sample."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import ctypes as C
import itertools, runpy, hashlib, json, math, sys
import numpy as np

HERE = Path(__file__).resolve().parent
reference = runpy.run_path(str(HERE/'profiles.py'))['sample']


class Cell(C.Structure):
    _fields_ = [('data',C.c_void_p),('ny',C.c_int64),('nx',C.c_int64),('type',C.c_int64)]


@lru_cache(maxsize=1)
def library():
    path = HERE/('sampler.dylib' if sys.platform=='darwin' else 'sampler.so')
    manifest = HERE/'native_build.json'
    for f,key in [(path,'library'),(HERE/'sampler.cpp','source')]:
        if not (manifest.is_file() and f.is_file() and
                hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(manifest.read_text())[key]):
            raise RuntimeError("Run python tool/build_native.py before using the native engine")
    return C.CDLL(str(path))


@lru_cache(maxsize=1)
def kernel():
    fn = library().ct_profiles_v2
    fn.argtypes = [C.c_void_p]*11
    fn.restype = C.c_int
    return fn


def sample(volume,xyz,normal,offsets,max_box=4_194_304):
    p,n,d = [np.require(q,dtype=np.float64,requirements=['C','A']) for q in (xyz,normal,offsets)]
    if p.ndim!=3 or p.shape[-1]!=3 or p.shape!=n.shape or not p.size:
        raise ValueError('xyz and normal must be H,W,3')
    if np.ndim(offsets)!=1 or not d.size or not np.isfinite(d).all() or max_box<8:
        raise ValueError('invalid offsets or work limit')
    h,w = p.shape[:2]
    length = np.linalg.norm(n,axis=-1)
    valid = np.isfinite(p).all(-1) & np.isfinite(length) & (length>1e-10)
    if np.any(np.abs(length[valid]-1)>1e-4):
        raise ValueError('normals must be unit XYZ in voxel space')
    if not valid.any():
        return reference(volume,p,n,d,max_box)
    a,b = (p,n) if valid.all() else (p[valid],n[valid])
    a,b = a.reshape(-1,3),b.reshape(-1,3)
    start,stop = a+d.min()*b, a+d.max()*b
    upper = np.asarray(volume.shape)-1
    low = np.minimum(start.min(0),stop.min(0))[::-1].clip(0,upper)
    high = np.maximum(start.max(0),stop.max(0))[::-1].clip(0,upper)
    base = np.floor(low).astype(np.int64)//volume.chunks
    span = np.ceil(high).astype(np.int64)//volume.chunks+1-base
    count = math.prod(map(int,span))
    # Limit extra live references even if the LRU evicts a block during this tile.
    if not 1<=count<=256 or count*math.prod(volume.chunks)>64*2**20:
        return reference(volume,p,n,d,max_box)
    keys = list(itertools.product(*(range(int(x),int(y)) for x,y in zip(base,base+span))))
    cells = (Cell*count)()
    keep = []
    for j,key in enumerate(keys):
        block = volume.get(key)
        if block is not None:
            # The sentinel is defined on the stored value. A tiny nonzero float64
            # can round to zero when converted to the native float32 buffer.
            if volume.zero_missing and block.dtype.kind=='f' and block.dtype.itemsize>4:
                return reference(volume,p,n,d,max_box)
            code = 1 if block.dtype==np.uint8 else 2
            arr = np.require(block,dtype=np.uint8 if code==1 else np.float32,requirements=['C','A'])
            cells[j] = Cell(arr.ctypes.data,arr.shape[1],arr.shape[2],code)
            keep.append(arr)
    meta = np.array([*volume.shape,*volume.chunks,*base,*span,h*w,len(d),count,
                     int(volume.zero_missing)],dtype=np.int64)
    ct = np.full((len(d),h,w),np.nan,dtype=np.float32)
    support = np.zeros_like(ct)
    reason = np.zeros(ct.shape,np.uint8)
    stats = np.zeros((count,3),np.int64)
    pairs = np.full((h*w,2),-1,np.int64)
    err = kernel()(meta.ctypes.data,C.addressof(cells),
                   *(q.ctypes.data for q in (p,n,d,valid,ct,support,reason,stats,pairs)))
    if err:
        raise RuntimeError(f'Native sampling failed with status {err}')
    if not np.array_equal(np.isfinite(ct),reason==0):
        raise ArithmeticError('invalid intensity after interpolation')
    repair = {key:dict(samples=int(s),profiles=int(r),alone=int(u))
              for key,(s,r,u) in zip(keys,stats) if s}
    paired = Counter()
    active = pairs[pairs[:,0]>=0]
    if active.size:
        bins = np.bincount(active[:,0]*count+active[:,1])
        paired = Counter({(keys[i//count],keys[i%count]):int(bins[i]) for i in np.flatnonzero(bins)})
    return dict(ct=ct,reason=reason,support=support,repair=repair,paired=paired)

def surface(mesh,yx,size,scale):
    grid=np.require(mesh,dtype=np.float64,requirements=['C','A'])
    if grid.ndim!=3 or grid.shape[2]!=3 or min(grid.shape[:2])<4:
        raise ValueError('need at least 4x4 mesh nodes in H,W,3')
    scale=np.require(scale,dtype=np.float64,requirements=['C','A'])
    if scale.shape!=(2,) or not np.isfinite(scale).all() or min(scale)<=0:
        raise ValueError('expected positive finite YX scale')
    if len(yx)!=2 or len(size)!=2 or min(yx)<0 or min(size)<1:
        raise ValueError('bad window')
    meta=np.array([*grid.shape[:2],*yx,*size],dtype=np.int64)
    points=np.empty((*size,3),np.float64)
    normals=np.empty_like(points)
    fn=library().ct_surface
    fn.argtypes=[C.c_void_p]*5
    fn.restype=C.c_int
    if fn(*(a.ctypes.data for a in (meta,scale,grid,points,normals))):
        raise RuntimeError('invalid surface inputs')
    return points,normals


