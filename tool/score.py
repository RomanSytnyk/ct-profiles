#!/usr/bin/env python3
"""Optional local CPU adapter for a verified Reader-v3 checkout and weights."""
import argparse
import hashlib
import os
from pathlib import Path
import runpy
import sys
import types
import numpy as np

MODEL_SHA = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
TREE_SHA = "db249e18e6dfa4cec0e0d788fa2d8f04c86c6e321b6b18d3f73bfb883ae9a18b"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(repo,weights):
    roots = ("ink-detection/koine_machines","vesuvius/src")
    files = sorted(str(f.relative_to(repo)) for d in roots for f in (repo/d).rglob("*.py") if f.is_file())
    listing = "".join(f"{digest(repo/name)}  {name}\n" for name in files)
    if hashlib.sha256(listing.encode()).hexdigest()!=TREE_SHA:
        raise ValueError("use the pinned Villa tree specified in README")
    if digest(weights)!=MODEL_SHA:
        raise ValueError("unexpected Reader-v3 weights")


def backend(repo,weights):
    """Call only in an isolated process with a trusted, local Villa checkout."""
    verify(repo,weights)
    for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_TELEMETRY"):
        os.environ[k]="1"
    if "vesuvius" in sys.modules or "koine_machines" in sys.modules:
        raise RuntimeError("run in a clean Python process")
    sys.path[0:0]=[str(repo/"ink-detection"),str(repo/"vesuvius/src")]
    namespace=types.ModuleType("vesuvius")
    namespace.__path__=[str(repo/"vesuvius/src/vesuvius")]
    sys.modules["vesuvius"]=namespace
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from koine_machines.inference import infer
    from vesuvius.image_proc.intensity.normalization import normalize_robust
    state=torch.load(str(weights),map_location="cpu",weights_only=True)
    pack=infer.build_repo_training_model_bundle(state,str(weights))
    if (pack.in_chans,pack.roi_size,pack.preprocessing)!=(17,384,"tifxyz_robust"):
        raise ValueError("incompatible model settings")
    model=pack.model.cpu().eval()

    @torch.inference_mode()
    def forward(data):
        d,h,w=data.shape
        if d!=17 or min(h,w)<64 or max(h,w)>384 or h%32 or w%32:
            raise ValueError("expected 17 layers and 64..384 pixels in multiples of 32")
        result=model(torch.from_numpy(np.ascontiguousarray(data,dtype=np.float32))[None,None])
        y,_=infer.logits_to_probabilities(result,image_hw=(h,w),logged_resize=True)
        return y[0,0].float().cpu().numpy()
    return forward,normalize_robust


def run(args):
    with np.load(args.tile,allow_pickle=False) as pack:
        data=pack["features"]
        valid=pack["complete"].astype(bool)
        if data.ndim!=3 or not (np.isfinite(data).all() and valid.shape==data.shape[1:]):
            raise ValueError("bad feature tile")
        if not np.array_equal(pack["observed"].all(0),valid):
            raise ValueError("ray status mismatch")
        if np.any(data[~pack["observed"].astype(bool)]!=0):
            raise ValueError("missing inputs must have neutral features")
        meta={k:pack[k] for k in ("window_yxhw","offsets","policy")}
    if args.out.exists():
        raise FileExistsError(args.out)
    predict,_=backend(args.villa,args.weights)
    result=predict(data) if valid.any() else np.full(valid.shape,np.nan,"f")
    if not np.all((result[valid]>=0)&(result[valid]<=1)):
        raise ArithmeticError("invalid probability")
    with args.out.open("xb") as f:
        np.savez_compressed(f,probability=np.where(valid,result,np.nan),complete=valid,
                            weights_sha256=MODEL_SHA,**meta)
    print("complete rays",int(valid.sum()),"of",valid.size)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("tile","out","villa","weights"):
        cli.add_argument("--"+key,type=Path,required=True)
    run(cli.parse_args())

