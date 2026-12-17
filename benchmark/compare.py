"""Compare local profile samplers on a common square surface window."""
import argparse, os, sys, json, runpy, subprocess, tempfile
from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter as wall
import numpy as np
import zarr
from numcodecs import blosc
blosc.set_nthreads(1)

ROOT=Path(__file__).resolve().parents[1]
P=runpy.run_path(str(ROOT/'tool/profiles.py'))
N=runpy.run_path(str(ROOT/'tool/native.py'))
api=runpy.run_path(str(ROOT/'tool/render.py'))
engines={'v1':P['sample'],'v2':N['sample'],'fill':N['sample']}

def vc(f,src,tmp,trial):
    out=tmp/f'out{trial}.npy'
    rep=tmp/f'rep{trial}.json'
    names=[]
    for field in ('xyz','normal','offsets17'):
        path=tmp/(field+'.npy')
        if not path.exists():np.save(path,f[field],allow_pickle=False)
        names.append(path)
    subprocess.run([sys.executable,'-I','-B',ROOT/'benchmark/reader.py',src,*names,out,rep,'2'],
                   check=True,env={**os.environ,'VCR_CACHE_MIB':'64','CT_ADAPTER':str(f['adapter'].resolve()),'BLOSC_NTHREADS':'1'})
    summary=json.loads(rep.read_text())
    assert summary['extra_workers']==0 and summary['bit_identical_repeats']
    return np.load(out),summary

def run(f,src,tag,tile=128):
    size=f['size']
    off=f['offsets17']
    fn=engines[tag]
    z=zarr.open_array(str(src),mode='r')
    start=wall()
    vol=P['Volume'].from_array(z,mirror=tag!='fill',cache_mib=64)
    data={name:np.empty((len(off),size,size),dtype) for name,dtype in
          [('ct','f4'),('reason','u1'),('support','f4')]}
    singles=defaultdict(Counter)
    pairs=Counter()
    for y in range(0,size,tile):
        for x in range(0,size,tile):
            s=np.s_[y:y+tile,x:x+tile]
            item=fn(vol,f['xyz'][s],f['normal'][s],off)
            for key,arr in data.items(): arr[(slice(None),*s)]=item[key]
            for k,entry in item['repair'].items():singles[k].update(entry)
            pairs.update(item['paired'])
    seconds=wall()-start
    return data,singles,pairs,dict(seconds=seconds,**vol.stats)

def diff(a,b):
    e=np.abs(a-b)
    return dict(n=int(e.size),mae=float(e.mean(dtype=np.float64)),p99=float(np.percentile(e,99)),
                mx=float(e.max()),over_one=int((e>1).sum()))

def verify(gold,result):
    a,k,p,_=gold
    b,k2,p2,_=result
    same=np.array_equal(a['reason'],b['reason'])
    mx=float(np.nanmax(np.abs(a['ct']-b['ct'])))
    ms=float(np.max(np.abs(a['support']-b['support'])))
    ok=bool(same and k==k2 and p==p2 and mx<=3e-5 and ms<=1e-6 and
            np.array_equal(np.isnan(a['ct']),np.isnan(b['ct'])))
    return dict(ok=ok,reasons=same,ledger=k==k2,pairs=p==p2,max_ct=mx,max_support=ms)


def compare(args):
    y,x,side=args.window
    if not 1<=side<=1536 or min(y,x)<0 or not 17<=args.reader_layers<=4096:
        raise ValueError('use a square window of side 1 to 1536 and at least 17 layers')
    if not (args.ct/'.zarray').is_file():raise ValueError('expected a local Zarr v2 array')
    arr=zarr.open_array(str(args.ct),mode='r')
    if arr.ndim!=3 or arr.dtype!=np.uint8 or arr.fill_value!=0:
        raise ValueError('this benchmark compares uint8 data with fill_value=0')
    xyz,normal=api['geometry'](args.surface,(y,x,side,side),N)(0,0,side,side)
    d=args.reader_layers
    f=dict(xyz=xyz,normal=normal,offsets17=(d-1)/2-np.arange(d//2-8,d//2+9),
           adapter=args.vc_adapter,size=side)
    N['kernel']()
    reference=run(f,args.ct,'v1')
    known=reference[0]['reason']==0
    result=dict(window=args.window,depth=d,mirror_reference_s=reference[3]['seconds'],
                offsets=f['offsets17'].tolist(),observed=int(known.sum()),total=int(known.size),
                complete=int(known.all(0).sum()),trials=[],checks=[],official=[])
    if not known.any():raise ValueError('no observed samples on this window')
    with tempfile.TemporaryDirectory() as work:
        order=['vc','v2','fill'] if args.vc_adapter else ['v2','fill']
        for j,tags in enumerate((order,list(reversed(order)))):
            times={}
            for tag in tags:
                if tag=='vc':
                    raw,meta=vc(f,args.ct,Path(work),j)
                    result['official'].append(meta)
                    times['vc'],times['repeat']=meta['seconds']
                    if not j: stock=raw
                    elif not np.array_equal(stock,raw,equal_nan=True):
                        raise ArithmeticError('unstable vc_reader outputs')
                else:
                    value=run(f,args.ct,tag)
                    times[tag]=value[3]['seconds']
                    if tag=='v2':
                        check=verify(reference,value)
                        result['checks'].append(check)
                        if not check['ok']:raise ArithmeticError(check)
                        if args.vc_adapter:
                            result['common_error']=diff(stock[known],value[0]['ct'][known])
                    elif args.vc_adapter:
                        ok=value[0]['reason']==0
                        result['nominal_error']=diff(stock[ok],value[0]['ct'][ok])
                        result['inside_absent']=int((ok&~known).sum())
                        result['nonzero_fill_absent']=int((ok&~known&(stock!=0)).sum())
                    del value
            result['trials'].append(times)
    if args.vc_adapter:
        result['within_one']=all(result[q]['mx']<=1. for q in ('nominal_error','common_error'))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',type=int,nargs=3,metavar=('Y','X','SIDE'),required=True)
    parser.add_argument('--ct',type=Path,required=True)
    parser.add_argument('--surface',type=Path,required=True)
    parser.add_argument('--reader-layers',type=int,required=True)
    parser.add_argument('--vc-adapter',type=Path,help='Trusted compiled adapter shared library')
    args=parser.parse_args()
    result=compare(args)
    print(json.dumps(result,indent=2,allow_nan=False))
    if result.get("within_one") is False:
        raise SystemExit("absolute CT discrepancy exceeds one intensity unit")

if __name__=='__main__':main()

