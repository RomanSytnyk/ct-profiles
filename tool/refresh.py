"""A local append-only mirror cache. Reuse unchanged output tiles across runs."""
from pathlib import Path
import hashlib
import json
from collections import Counter
import numpy as np
import zarr


def hash_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tile_hash(data):
    h = hashlib.sha256()
    for k in ('ct','reason','support'):
        h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()


class TileIndex:
    def __init__(self,args,volume,offsets):
        self.ct=args.ct
        self.tiles={}
        self.old=None
        self.reused=0
        self.present={}
        self.source=zarr.open_array(str(self.ct),mode='r')
        files=[args.surface]
        if args.surface.is_dir():
            files=[args.surface/q for q in ('x.tif','y.tif','z.tif','meta.json','mask.tif')
                   if (args.surface/q).is_file()]
        here=Path(__file__).resolve().parent
        algorithm=['render.py','profiles.py','refresh.py']
        if args.engine=='native':
            algorithm+=['native.py','sampler.cpp','native_build.json']
        self.settings=dict(revision=3,engine=args.engine,algorithm={n:hash_file(here/n) for n in algorithm},
                           shape=list(volume.shape),chunks=list(volume.chunks),
                           path=hashlib.sha256(str(self.ct.resolve()).encode()).hexdigest(),
                           zarray=hash_file(self.ct/'.zarray'),surface=[hash_file(f) for f in files],
                           offsets=offsets.tolist(),window=args.window,tile=args.tile,
                           zero_missing=args.zero_missing,pitch_um=args.pitch_um)
        if args.refresh is not None:
            if args.refresh.resolve() in args.out.resolve().parents:
                raise ValueError("use a new sibling output, never a subdirectory of the previous result")
            old = zarr.open_group(str(args.refresh),mode='r')
            path=args.refresh/"index.json"
            if old.attrs.get("index_sha256")!=hash_file(path):
                raise ValueError("unverified previous tile index")
            content=json.loads(path.read_text())
            if content["settings"]!=self.settings:
                raise ValueError("source or sampling configuration changed. Run a fresh extraction.")
            self.present=content["present"]
            self.check_existing()
            self.old=old
            self.records=content["tiles"]

        read=volume.read
        def track(k):
            name=self.source._chunk_key(k)
            stat=self.stamp(name)
            block=read(k)
            if block is not None:
                if stat is None:
                    raise RuntimeError("mirror changed during read")
                if self.present.setdefault(name,stat)!=stat or self.stamp(name)!=stat:
                    raise RuntimeError("mirror changed during read")
            return block
        volume.read=track

    def stamp(self,name):
        try:
            s=(self.ct/name).stat()
            return [s.st_size,s.st_mtime_ns]
        except FileNotFoundError:
            return None

    def check_existing(self):
        for name,stamp in self.present.items():
            if self.stamp(name)!=stamp:
                raise ValueError(f"source is not append-only, changed chunk {name}")

    def cached(self,i,j,sl):
        if self.old is None:
            return None
        r=self.records[f"{i},{j}"]
        missing={tuple(key):row for key,row in r['repair']}
        if any(self.stamp(self.source._chunk_key(k)) is not None for k in missing):
            return None
        tile=dict(ct=self.old['0'][sl],reason=self.old['reason'][sl],support=self.old['support'][sl],
                  repair=missing,paired=Counter({(tuple(a),tuple(b)):v for a,b,v in r['paired']}))
        if tile_hash(tile)!=r['sha256']:
            raise ValueError("cached data corrupt, run a fresh extraction")
        self.reused+=1
        return tile

    def store(self,i,j,tile):
        self.tiles[f"{i},{j}"]=dict(sha256=tile_hash(tile),
            repair=list(tile['repair'].items()),paired=[[a,b,v] for (a,b),v in tile['paired'].items()])

    def save(self,folder):
        self.check_existing()
        for record in self.tiles.values():
            for key,_ in record['repair']:
                if self.stamp(self.source._chunk_key(tuple(key))) is not None:
                    raise RuntimeError('missing block appeared during extraction')
        path=folder/'index.json'
        path.write_text(json.dumps(dict(settings=self.settings,tiles=self.tiles,
                                         present=self.present),sort_keys=True,allow_nan=False))
        return dict(index_sha256=hash_file(path),tiles_reused=self.reused,
                    tiles_sampled=len(self.tiles)-self.reused)

