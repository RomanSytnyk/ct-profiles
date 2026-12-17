"""Build the optional local C++ sampler. No downloads or build-system probes."""
import sys, subprocess, os, json, hashlib, platform, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    source=HERE/'sampler.cpp'
    target=HERE/('sampler.dylib' if sys.platform=='darwin' else 'sampler.so')
    if sys.platform not in ('darwin','linux'):
        raise RuntimeError("supported compiler platforms are macOS and Linux")
    flags=['-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off',
           '-dynamiclib' if sys.platform=='darwin' else '-shared']
    compiler=os.environ.get('CXX','c++')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        f=Path(tmp)/target.name
        subprocess.run([compiler,*flags,str(source),'-o',str(f)],check=True)
        record=dict(source=sha(source),library=sha(f),machine=platform.machine(),
                    flags=flags,compiler=compiler)
        meta=Path(tmp)/'native_build.json'
        meta.write_text(json.dumps(record,indent=2)+'\n')
        f.replace(target)
        meta.replace(HERE/meta.name)
    print(target.name,record)
if __name__=='__main__':main()

