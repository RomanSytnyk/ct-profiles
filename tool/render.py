#!/usr/bin/env python3
"""Stream CT profiles and support information to a local Zarr v2 group."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"profiles.py"))
F = runpy.run_path(str(HERE/"features.py"))


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='operation',required=True)
    r = commands.add_parser("extract",help="Sample a local array at surface-normal offsets")
    r.add_argument("--ct",type=Path,required=True,help="Local .npy or Zarr v2 3D array, e.g. scan.zarr/0")
    r.add_argument("--storage",choices=("sparse","mirror","inventory"),required=True,
                   help="Missing key = Zarr fill, unknown CT block, or use explicit missing list")
    r.add_argument("--missing",type=Path,help="JSON list of missing [cz,cy,cx] chunk indices for inventory")
    r.add_argument("--surface",type=Path,required=True,help="tifxyz directory or NPZ containing xyz,normal")
    r.add_argument("--window",nargs=4,type=int,required=True,metavar=("Y","X","H","W"))
    direction = r.add_mutually_exclusive_group()
    direction.add_argument("--offsets",nargs='+',type=float,help="Signed offsets in voxel units, in output order")
    direction.add_argument("--reader-layers",type=int,help="Central 17 layer offsets for the given original depth")
    r.add_argument("--flip",action="store_true",help="Negate signed offsets")
    r.add_argument("--zero-missing",action="store_true",help="Only for inputs that use zero as a sentinel")
    r.add_argument("--cache-mib",type=int,default=64)
    r.add_argument("--engine",choices=("python","native"),default="python")
    r.add_argument("--tile",type=int,default=64)
    r.add_argument("--pitch-um",type=float,help="Optional isotropic voxel pitch for metadata")
    r.add_argument("--out",type=Path,required=True,help="New directory for output Zarr group")
    r.add_argument("--refresh",type=Path,help="Revisit affected tiles from a previous append-only mirror run")
    t = commands.add_parser("features",help="Save normalized features and prediction mask for a single model tile")
    t.add_argument("--profiles",type=Path,required=True)
    t.add_argument("--window",nargs=4,required=True,type=int,metavar=("Y","X","H","W"))
    t.add_argument("--policy",choices=("depth","ray"),default="depth")
    t.add_argument("--out",type=Path,required=True)
    return root


def source(args):
    if (args.storage=="inventory") != (args.missing is not None):
        raise ValueError("use --missing exactly with --storage inventory")
    missing = [] if args.missing is None else json.loads(args.missing.read_text())
    if not isinstance(missing,list):
        raise ValueError("expected a list of chunk indices")
    if args.ct.suffix.lower()==".npy":
        if args.storage!="sparse":
            raise ValueError("use sparse for dense NPY. Encode missing voxels as NaN.")
        array = np.load(args.ct,mmap_mode="r",allow_pickle=False)
    else:
        if not (args.ct/".zarray").is_file():
            raise ValueError("--ct must name the actual v2 array, not its parent group")
        array = zarr.open_array(str(args.ct),mode="r")
        if array.fill_value is None and args.storage!="mirror":
            raise ValueError("undefined Zarr fill. Use mirror or provide a defined fill.")
    if array.ndim!=3 or array.dtype.kind not in "iuf":
        raise ValueError("expected real ZYX voxels")
    return P["Volume"].from_array(array,unavailable=missing,mirror=args.storage=="mirror",
                                  cache_mib=args.cache_mib,zero_missing=args.zero_missing)


def geometry(path,window,backend=P):
    y,x,h,w = window
    if min(y,x)<0 or min(h,w)<1:
        raise ValueError("invalid output window")
    if path.is_dir():
        mesh,scale = P["mesh_files"](path)
        if (y+h-.5)*scale[0]>mesh.shape[0] or (x+w-.5)*scale[1]>mesh.shape[1]:
            raise ValueError("window exceeds the mesh canvas")
        mesh = np.require(mesh,dtype=np.float64,requirements=["C","A"])
        return lambda i,j,m,n:backend["surface"](mesh,(y+i,x+j),(m,n),scale)
    with np.load(path,allow_pickle=False) as data:
        xyz,normal = data["xyz"],data["normal"]
    if xyz.ndim!=3 or xyz.shape!=normal.shape or xyz.shape[-1]!=3 or y+h>xyz.shape[0] or x+w>xyz.shape[1]:
        raise ValueError("expected two H,W,3 arrays covering the window")
    def fetch(i,j,m,n):
        s = np.s_[y+i:y+i+m,x+j:x+j+n]
        return xyz[s],normal[s]
    return fetch


def offsets(args):
    if args.reader_layers is not None:
        d = args.reader_layers
        if d<17:
            raise ValueError("reader-layers must be >=17")
        off = (d-1)/2 - np.arange(d//2-8,d//2+9,dtype=float)
    else:
        off = np.asarray(args.offsets if args.offsets is not None else np.arange(8,-9,-1),float)
    if not np.isfinite(off).all() or len(set(off))!=len(off):
        raise ValueError("invalid or duplicate offsets")
    return -off if args.flip else off


def extract(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.tile<1 or args.tile>256:
        raise ValueError("tile must be between 1 and 256")
    if args.pitch_um is not None and not 0<args.pitch_um<float("inf"):
        raise ValueError("voxel pitch must be positive")
    off = offsets(args)
    if len(off)*args.tile**2>2_000_000:
        raise ValueError("reduce --tile for the requested depth")
    if args.refresh and args.storage!="mirror":
        raise ValueError("--refresh requires an append-only mirror")
    backend = P if args.engine=='python' else runpy.run_path(str(HERE/'native.py'))
    sample = backend['sample']
    vol = source(args)
    index = None
    if args.storage=="mirror":
        index=runpy.run_path(str(HERE/"refresh.py"))["TileIndex"](args,vol,off)
    read_mesh = geometry(args.surface,args.window,backend)
    y,x,h,w = args.window
    side = args.tile
    ledger = defaultdict(Counter)
    paired = Counter()
    count = Counter()
    for path in (args.ct,args.surface):
        if path.is_dir() and path.resolve() in args.out.resolve().parents:
            raise ValueError("place the output outside source directories")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent,prefix=".profiles-") as work:
        new = Path(work)/"result"
        group = zarr.open_group(str(new),mode="w")
        arrays = {}
        for name,dtype in (("0","f4"),("reason","u1"),("support","f4")):
            arrays[name]=group.create_dataset(name,shape=(len(off),h,w),chunks=(len(off),min(side,h),min(side,w)),
                                              dtype=dtype,fill_value=255 if name=="reason" else 0)
            arrays[name].attrs["_ARRAY_DIMENSIONS"]=["depth","y","x"]
        complete=group.create_dataset("complete",shape=(h,w),chunks=(min(side,h),min(side,w)),dtype="u1")
        complete.attrs["_ARRAY_DIMENSIONS"]=["y","x"]
        for i in range(0,h,side):
            for j in range(0,w,side):
                m,n = min(side,h-i),min(side,w-j)
                sl = np.s_[:,i:i+m,j:j+n]
                z = index.cached(i,j,sl) if index is not None else None
                if z is None:
                    pos,norm = read_mesh(i,j,m,n)
                    z = sample(vol,pos,norm,off)
                    z["ct"][z["reason"]!=0]=0
                if index is not None:
                    index.store(i,j,z)
                arrays["0"][sl] = z["ct"]
                for key in ("reason","support"):
                    arrays[key][sl] = z[key]
                valid = z["reason"]==0
                rays = valid.all(axis=0)
                complete[i:i+m,j:j+n] = rays.astype("u1")
                count["observed_samples"] += int(valid.sum())
                count["complete_profiles"] += int(rays.sum())
                count["partial_profiles"] += int((valid.any(axis=0)&~rays).sum())
                count["empty_profiles"] += int((~valid.any(axis=0)).sum())
                for bit,label in P["BITS"].items():
                    count[label] += int(((z["reason"]&bit)!=0).sum())
                paired.update(z["paired"])
                for key,row in z["repair"].items():
                    ledger[key].update(row)
        order=sorted(ledger,key=lambda k:(-ledger[k]["alone"],-ledger[k]["samples"],k))
        with (new/"repair.csv").open("x",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["cz","cy","cx","alone","profiles","samples"])
            for key in order:
                row=ledger[key]
                writer.writerow([*key,row["alone"],row["profiles"],row["samples"]])
        with (new/"joint.csv").open("x",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["az","ay","ax","bz","by","bx","joint_only"])
            for pair in sorted(paired):
                writer.writerow([*pair[0],*pair[1],paired[pair]])
        info=dict(engine=args.engine,best_pair=P["best_pair"](ledger,paired),schema="ct-profiles/1",ct=args.ct.name,surface=args.surface.name,
                  storage=args.storage,zero_missing=args.zero_missing,ct_shape_zyx=vol.shape,
                  ct_chunks_zyx=vol.chunks,window_yxhw=args.window,pitch_um=args.pitch_um,
                  offsets=off.tolist(),normal="du cross dv for tifxyz, supplied for npz",
                  reason_bits={str(k):v for k,v in P["BITS"].items()},
                  unknown_ct_value="0, always check reason",counts=dict(count),
                  missing_keys=len(ledger),reads=dict(vol.stats),
                  inventory_sha256=hashlib.sha256(args.missing.read_bytes()).hexdigest() if args.missing else None)
        if index is not None:
            info.update(index.save(new))
        group.attrs.update(info)
        (new/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        if args.out.exists():
            raise FileExistsError(args.out)
        os.rename(new,args.out)
    return info


def features(args):
    group=zarr.open_group(str(args.profiles),mode="r")
    y,x,h,w=args.window
    d,height,width=group["0"].shape
    if min(y,x)<0 or min(h,w)<1 or y+h>height or x+w>width:
        raise ValueError("feature window must lie within the output array")
    sl=np.s_[:,y:y+h,x:x+w]
    mask=group["reason"][sl]==0
    z,ok=F["robust"](group["0"][sl],mask,args.policy)
    with args.out.open("xb") as f:
        np.savez_compressed(f,features=z,complete=ok,observed=mask,offsets=group.attrs["offsets"],
                            policy=args.policy,window_yxhw=args.window)
    return dict(shape=z.shape,complete_profiles=int(ok.sum()))


if __name__=="__main__":
    from numcodecs import blosc
    blosc.set_nthreads(1)
    args = parser().parse_args()
    print(json.dumps((extract if args.operation=="extract" else features)(args),indent=2))


