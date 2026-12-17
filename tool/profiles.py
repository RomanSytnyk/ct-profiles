"""Strict sampling of CT profiles from local volumes. Axis order is explicit throughout."""
from collections import Counter, OrderedDict, defaultdict
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import map_coordinates

MESH, OUTSIDE, ABSENT, BAD_VALUE, MASKED_ZERO = 1, 2, 4, 8, 16
BITS = {MESH: "geometry", OUTSIDE: "outside", ABSENT: "absent_chunk",
        BAD_VALUE: "nonfinite", MASKED_ZERO: "masked_zero"}


class Volume:
    """Read aligned chunks. The callback takes a ZYX index and returns an array or None."""
    def __init__(self, shape, chunks, read, cache_mib=64, zero_missing=False):
        self.shape = tuple(map(int, shape))
        self.chunks = tuple(map(int, chunks))
        if min(self.shape+self.chunks) < 1 or len(self.shape) != 3 or len(self.chunks) != 3:
            raise ValueError("expected a single 3D ZYX array")
        self.read = read
        self.limit = int(cache_mib * 2**20)
        if self.limit < 0:
            raise ValueError("negative cache size")
        self.zero_missing = zero_missing
        self.lru = OrderedDict()
        self.nbytes = 0
        self.stats = Counter()

    def get(self, key):
        if key in self.lru:
            self.stats["cache_hits"] += 1
            self.lru.move_to_end(key)
            return self.lru[key]
        a = self.read(key)
        self.stats["chunk_calls"] += 1
        if a is None:
            self.stats["missing_calls"] += 1
            return None
        a = np.asarray(a)
        expected = tuple(min(c, n-i*c) for n,c,i in zip(self.shape,self.chunks,key))
        if a.ndim != 3 or a.dtype.kind not in 'iuf' or a.shape not in (expected, self.chunks):
            raise ValueError(f"bad chunk {key}, expected {expected}, got {a.shape}")
        self.stats["decoded_bytes"] += a.nbytes
        if a.nbytes <= self.limit:
            while self.nbytes + a.nbytes > self.limit:
                self.nbytes -= self.lru.popitem(last=False)[1].nbytes
            self.lru[key] = a
            self.nbytes += a.nbytes
        return a

    @classmethod
    def from_array(cls, arr, chunks=None, unavailable=(), mirror=False, **kwargs):
        if chunks is None:
            chunks = getattr(arr, "chunks", None) or (64,64,64)
        chunks = tuple(chunks)
        if len(chunks)!=3 or any(not isinstance(i,(int,np.integer)) or i<1 for i in chunks):
            raise ValueError("chunk dimensions must be three positive integers")
        unavailable = {tuple(k) for k in unavailable}
        grid = tuple((n+c-1)//c for n,c in zip(arr.shape,chunks))
        for key in unavailable:
            if len(key)!=3 or any(type(i) is not int or i<0 or i>=n for i,n in zip(key,grid)):
                raise ValueError(f"bad index in missing list {key}")
        if mirror and (not hasattr(arr, "_chunk_key") or chunks!=tuple(arr.chunks)):
            raise ValueError("mirror policy needs a local Zarr v2 array")

        def read(k):
            if k in unavailable:
                return None
            if mirror and arr._chunk_key(k) not in arr.chunk_store:
                return None
            region = tuple(slice(i*c,(i+1)*c) for i,c in zip(k,chunks))
            return arr[region]
        return cls(arr.shape, chunks, read, **kwargs)

    def box(self, lo, hi):
        shape = tuple(hi-lo)
        a = np.zeros(shape, np.float32)
        flag = np.zeros(shape, np.uint8)
        missing = []
        chunks = np.array(self.chunks)
        for key in product(*(range(i,j+1) for i,j in zip(lo//chunks,(hi-1)//chunks))):
            start = chunks * key
            l, h = np.maximum(start,lo), np.minimum(start+chunks,hi)
            def window(origin):
                return tuple(slice(x,y) for x,y in zip(l-origin,h-origin))
            x = self.get(key)
            if x is None:
                flag[window(lo)] = ABSENT
                missing.append((key,l,h))
            else:
                y = x[window(start)]
                dest = window(lo)
                a[dest] = y
                if self.zero_missing:
                    flag[dest][y == 0] = MASKED_ZERO
        bad = ~np.isfinite(a)
        flag[bad] = BAD_VALUE
        a[flag != 0] = 0
        return a,flag,missing


def sample(volume, xyz, normal, offsets, max_box=4_194_304):
    """Sample a single surface tile. Nonzero reasons always yield NaN intensity.

    Per-sample weights describe in-bounds measured support. Exact validity is
    encoded by reason, never by comparing rounded weights with 1.0.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.float64)
    if xyz.ndim!=3 or xyz.shape[-1]!=3 or xyz.shape!=normal.shape or not xyz.size:
        raise ValueError("xyz and normal must be H,W,3")
    if off.ndim!=1 or not off.size or not np.isfinite(off).all() or max_box<8:
        raise ValueError("invalid offsets or work limit")
    height,width = xyz.shape[:2]
    stride = height*width
    shape = (len(off), height, width)
    flags = np.zeros(shape, np.uint8).reshape(-1)
    value = np.full(flags.size, np.nan, np.float32)
    weight = np.zeros(flags.size, np.float32)
    norm = np.linalg.norm(normal,axis=-1)
    good = np.isfinite(xyz).all(-1) & np.isfinite(norm) & (norm>1e-10)
    if np.any(np.abs(norm[good]-1) > 1e-4):
        raise ValueError("normals must be unit XYZ in voxel space")
    pos = (xyz[None] + off[:,None,None,None]*normal[None])[...,::-1].reshape(-1,3)
    flags.reshape(shape)[:,~good] = MESH
    boundary = np.array(volume.shape)
    outside = np.any((pos<0)|(pos>boundary-1),axis=1)
    flags[(flags==0)&outside] = OUTSIDE
    candidate = (flags!=MESH)&((pos>-1)&(pos<boundary)).all(axis=1)
    touched = defaultdict(list)

    def compute(ids):
        if not len(ids):
            return
        q = pos[ids]
        lo = np.maximum(0,np.floor(q.min(0)).astype(np.int64))
        hi = np.minimum(boundary,np.ceil(q.max(0)).astype(np.int64)+1)
        if np.prod(hi-lo,dtype=float)>max_box:
            # Bisect in CT space even if the mesh jumps between sheets.
            dim = np.argmax(hi-lo)
            pivot = (lo[dim]+hi[dim]-1)*0.5
            left = q[:,dim] < pivot
            if not left.any() or left.all():
                raise RuntimeError("could not subdivide a disconnected patch")
            compute(ids[left])
            compute(ids[~left])
            return
        box,flag,gaps = volume.box(lo,hi)
        local = (q-lo).T
        def interp(src, dtype):
            return map_coordinates(src,local,output=dtype,order=1,mode="grid-constant",
                                   cval=0,prefilter=False)
        value[ids] = interp(box,np.float32)
        if np.any(flag) or outside[ids].any():
            weight[ids] = interp(flag==0,np.float32)
            # Do not infer existence from a rounded interpolation of a mask.
            # At exact lattice points floor and ceil coincide, so zero-weight
            # neighbours cannot be counted. Clip only for the flag lookup.
            if flag.any():
                zyx = np.clip(local,0,(hi-lo-1)[:,None])
                bounds = [(np.floor(d).astype(np.intp),np.ceil(d).astype(np.intp)) for d in zyx]
                required = np.zeros(len(ids),np.uint8)
                for corner in product(*bounds):
                    required |= flag[corner]
                flags[ids] |= required
            for key,l,h in gaps:
                hit = ((q>l-1)&(q<h)).all(1)
                if hit.any():
                    touched[key].append(ids[hit])
        else:
            weight[ids] = 1
    compute(np.flatnonzero(candidate))
    value[flags!=0] = np.nan
    if not np.array_equal(np.isfinite(value),flags==0):
        raise ArithmeticError("invalid intensity after interpolation")
    # Each unavailable block gets credit only for rays with no other impediment.
    counts = np.zeros(stride, np.int32)
    bad_ray = np.any((flags.reshape(len(off),stride)&(255-ABSENT))!=0,axis=0)
    rays = {}
    for key,parts in touched.items():
        ids = np.concatenate(parts)
        rays[key] = np.unique(ids % stride)
        counts[rays[key]] += 1
    ledger = {}
    for key,idx in rays.items():
        ledger[key] = dict(samples=sum(map(len,touched[key])), profiles=len(idx),
                           alone=int(np.sum((counts[idx]==1)&~bad_ray[idx])))
    return dict(ct=value.reshape(shape), reason=flags.reshape(shape),
                support=weight.reshape(shape), repair=ledger,
                paired=joint_counts(rays,counts,bad_ray))


def joint_counts(rays, counts, bad_ray):
    """Count rays whose only two obstacles are blocks A and B."""
    both = (counts==2)&~bad_ray
    if not both.any():
        return Counter()
    keys = sorted(rays)
    first = np.full(len(counts),-1,dtype=np.int64)
    last = first.copy()
    for i,k in enumerate(keys):
        idx = rays[k]
        two = idx[both[idx]]
        first[two[first[two]<0]] = i
        last[two] = i
    code,n = np.unique(first[both]*len(keys)+last[both],return_counts=True)
    return Counter({(keys[c//len(keys)],keys[c%len(keys)]):int(v) for c,v in zip(code,n)})


def best_pair(ledger, paired):
    """Exact equal-cost two-block solution in O(K log K + E) time.

    A pair with no joint gain cannot beat the top two singleton gains.
    """
    top = sorted(ledger,key=lambda k:(-ledger[k]['alone'],k))[:2]
    if len(top)<2:
        return None
    def score(pair):
        a,b = pair
        return ledger[a]['alone']+ledger[b]['alone']+paired.get(pair,0)
    winner = tuple(sorted(top))
    for pair in paired:
        if (-score(pair),pair)<(-score(winner),winner):
            winner = pair
    return dict(keys=winner,alone_plus_joint=int(score(winner)),joint=int(paired.get(winner,0)))


def surface(mesh, yx, size, scale):
    """Interpolate tifxyz nodes and take the normalized X-tangent cross Y-tangent."""
    mesh = np.asarray(mesh)
    if mesh.ndim!=3 or mesh.shape[-1]!=3 or min(mesh.shape[:2])<4:
        raise ValueError("need at least 4x4 mesh nodes in H,W,3")
    sy,sx = scale
    if not np.isfinite(scale).all() or min(scale)<=0 or min(yx)<0 or min(size)<1:
        raise ValueError("bad scale or surface window")
    y,x = np.indices(size,dtype=float)
    y = (y+yx[0]+.5)*sy
    x = (x+yx[1]+.5)*sx
    h,w = mesh.shape[:2]
    def bilinear(gy,gx):
        i = np.clip(np.floor(gy).astype(int),0,h-2)
        j = np.clip(np.floor(gx).astype(int),0,w-2)
        valid = (gy>=0)&(gy<=h-1)&(gx>=0)&(gx<=w-1)
        fy,fx = gy-i,gx-j
        out = np.zeros((*size,3),float)
        for dy,wy in enumerate((1-fy,fy)):
            for dx,wx in enumerate((1-fx,fx)):
                q = mesh[i+dy,j+dx]
                wt = wy*wx
                valid &= (wt==0)|(np.isfinite(q).all(-1)&(q>=0).all(-1))
                out += np.where(wt[...,None]!=0,q,0)*wt[...,None]
        return out, valid
    centre,ok = bilinear(y,x)
    v,u = y.clip(1,h-3),x.clip(1,w-3)
    def tangent(dy,dx):
        a,b = bilinear(v+dy,u+dx)
        c,d = bilinear(v-dy,u-dx)
        return a-c,b&d
    tu,a = tangent(0,1)
    tv,b = tangent(1,0)
    n = np.cross(tu,tv)
    length = np.linalg.norm(n,axis=-1)
    ok &= a & b & (length>1e-10)
    n /= np.maximum(length[...,None],1e-10)
    return np.where(ok[...,None],centre,np.nan),np.where(ok[...,None],n,np.nan)


def mesh_files(folder):
    import tifffile
    folder = Path(folder)
    meta = json.loads((folder/"meta.json").read_text())
    scale = np.asarray(meta["scale"], float)
    if scale.shape != (2,) or scale[0]!=scale[1]:
        raise ValueError("this adapter requires isotropic tifxyz scale")
    xyz = np.stack([tifffile.imread(folder/(axis+".tif"),maxworkers=1)
                    for axis in "xyz"],axis=-1)
    if (folder/"mask.tif").exists():
        m = tifffile.imread(folder/"mask.tif",maxworkers=1)
        h,w = xyz.shape[:2]
        if m.ndim!=2 or m.shape[0]%h or m.shape[1]%w:
            raise ValueError("mask.tif size must be an integer multiple of the node grid")
        live = (np.isfinite(m)&(m>0)).reshape(h,m.shape[0]//h,w,m.shape[1]//w).all((1,3))
        xyz = np.where(live[...,None],xyz,np.nan)
    return xyz,tuple(scale)

