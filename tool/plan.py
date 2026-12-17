"""Choose recoverable CT chunks from the saved repair and joint tables."""
from pathlib import Path
import runpy, argparse, csv, json
best_pair=runpy.run_path(str(Path(__file__).with_name('profiles.py')))['best_pair']


def plan(ledger,paired,available=None):
    if available is None:
        allowed=set(ledger)
    else:
        if not isinstance(available,(list,tuple,set)) or any(
            not isinstance(a,(list,tuple)) or len(a)!=3 or
            any(type(n) is not int or n<0 for n in a) for a in available):
            raise ValueError('expected a list of non-negative integer ZYX indices')
        allowed={tuple(k) for k in available}.intersection(ledger)
    singles={k:ledger[k] for k in allowed}
    edges={(a,b):count for (a,b),count in paired.items() if a in allowed and b in allowed}
    def rank(metric):
        return sorted(allowed,key=lambda k:(-singles[k][metric],k))
    def score(keys):
        return sum(singles[k]['alone'] for k in keys)+edges.get(tuple(keys),0)
    one=rank('alone')[:1]
    result=dict(eligible=len(allowed),single=one,one_gain=score(one),best_pair=best_pair(singles,edges))
    if len(allowed)>=2:
        for metric in ('samples','profiles','alone'):
            keys=sorted(rank(metric)[:2])
            result[metric]=dict(keys=keys,alone_plus_joint=score(keys))
    return result


def read(folder):
    with (folder/'repair.csv').open(newline='') as fp:
        rows={tuple(int(r['c'+c]) for c in 'zyx'):{k:int(r[k]) for k in ('alone','profiles','samples')}
              for r in csv.DictReader(fp)}
    with (folder/'joint.csv').open(newline='') as fp:
        joint={tuple(tuple(int(r[c+n]) for n in 'zyx') for c in 'ab'):int(r['joint_only'])
               for r in csv.DictReader(fp)}
    return rows,joint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles',type=Path)
    parser.add_argument('--available',type=Path,help='JSON list of retrievable [cz,cy,cx] keys')
    args=parser.parse_args()
    allowed=json.loads(args.available.read_text()) if args.available else None
    print(json.dumps(plan(*read(args.profiles),allowed),indent=2))


if __name__=='__main__':main()
