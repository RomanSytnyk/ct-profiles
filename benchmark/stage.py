"""Recreate a private test subset from a local authorized, original Zarr v2 array."""
from pathlib import Path
import argparse, tempfile, hashlib, json
import zarr
import numpy as np
from numcodecs import blosc, Blosc
blosc.set_nthreads(1)
FIELDS=json.loads(Path(__file__).with_name('fields.json').read_text())


def stage(name,source,out,codec='raw'):
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    if not (source/'.zarray').is_file():raise ValueError('supply the source array directory')
    if source.resolve() in out.resolve().parents:
        raise ValueError('place the new subset outside the source')
    spec=FIELDS[name]
    shape=spec['shape']
    raw=zarr.open_array(str(source),mode='r')
    if raw.chunks!=(128,128,128) or raw.dtype!=np.uint8 or raw.ndim!=3:
        raise ValueError('expected 128 cubed uint8 blocks')
    if not name.endswith('343P') and tuple(shape)!=raw.shape:
        raise ValueError('unexpected volume dimensions')
    if codec not in ('raw','blosc'):raise ValueError('unsupported codec')
    compressor=None if codec=='raw' else Blosc(cname='zstd',clevel=3,shuffle=1)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder=Path(tmp)/'subset'
        dest=zarr.open_array(str(folder),mode='w-',shape=shape,chunks=raw.chunks,fill_value=0,
                             dtype='u1',compressor=compressor,dimension_separator='/')
        for k,digest in spec['blocks']:
            key=raw._chunk_key(tuple(k))
            if key not in raw.chunk_store:
                raise FileNotFoundError(f'missing source block {k}')
            block=raw.chunk_store[key]
            if len(block)!=128**3 or hashlib.sha256(block).hexdigest()!=digest:
                raise ValueError(f'expected original uncompressed object for {k}')
            a=np.frombuffer(block,dtype='u1').reshape(raw.chunks)
            region=tuple(slice(i*128,(i+1)*128) for i in k)
            actual=tuple(slice(min(128,n-i*128)) for n,i in zip(shape,k))
            dest[region]=a[actual]
            if not np.array_equal(a[actual],dest[region]):raise IOError(k)
        if out.exists() or out.is_symlink():raise FileExistsError(out)
        folder.rename(out)
    return dict(blocks=len(spec['blocks']),codec=codec,window=spec['window'],
                reader_layers=spec['reader_layers'],surface=spec['surface'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field',choices=list(FIELDS))
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--codec',choices=['raw','blosc'],default='raw')
    args=parser.parse_args()
    print(json.dumps(stage(args.field,args.source,args.out,args.codec),indent=2))

if __name__=='__main__':main()
