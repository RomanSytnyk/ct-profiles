"""Audit the aggregate results using only the CSV files and the standard library."""
from pathlib import Path
import csv, json
from statistics import mean

D=Path(__file__).resolve().parent
def read(name):
    with (D/(name+'.csv')).open(newline='') as fp:
        return list(csv.DictReader(fp))

data=read('sampling')
exp=read('export')
timing=read('timing')
pairs=read('pairs')
checks=read('holdout')
assert (len(data),len(exp),len(timing),len(pairs),len(checks))==(8,16,48,96,12)
for row in data:
    assert int(row['samples'])==sum(int(row[k]) for k in ('observed','inside_absent','outside'))
    assert row['masks_and_ledgers_match']=='True' and float(row['support_max'])<=1e-6
    assert float(row['python_max'])<=3e-5
for row in data+checks:
    assert float(row['nominal_max'])<=1 and float(row['common_max'])<=1
for row in exp:
    assert int(row['after'])-int(row['before'])==int(row['predicted'])==int(row['recovered'])
    assert row['refresh_matches']=='True' and float(row['refresh_max'])==0 and float(row['python_max'])<=3e-5
for row in pairs:
    assert int(row['best_pair'])==int(row['exhaustive'])==max(int(row[k]) for k in ('samples','profiles','alone','best_pair'))

def section(rows,keys,repeats):
    fields=sorted({v['field'] for v in rows})
    groups=[[v for v in rows if v['field']==f] for f in fields]
    assert all(len(g)==repeats for g in groups)
    return {k:sum(mean(float(r[k]) for r in g) for g in groups) for k in keys}

def totals(rows,*keys):
    return {key:sum(int(r[key]) for r in rows) for key in keys}

sums=totals(data,'samples','observed','inside_absent','outside','nonzero_if_filled','complete')
sums['common_mae']=sum(float(r['common_mae'])*int(r['observed']) for r in data)/sums['observed']
sums['max_common_error']=max(float(r['common_max']) for r in data)
for size in ('768','1024','all','scrolls'):
    include=lambda r:(size=='all' or r['field'].startswith(size+'_') or
                     (size=='scrolls' and '343P' not in r['field']))
    initial=section([v for v in timing if v['stage']=='initial' and include(v)],['python','native_initial'],2)
    rows=[v for v in timing if v['stage']=='followup' and include(v)]
    follow=section(rows,['native_initial','native_final','vc','vc_repeat','fill'],4)
    for k in ['native_final','fill']:
        names=set(v['field'] for v in rows)
        follow[k+'_wins']=sum(sum(float(v[k])-float(v['vc']) for v in rows if v['field']==f)<0 for f in names)
    full=section([v for v in exp if include(v)],['python','native','refresh','fresh_bytes','refresh_bytes'],2)
    sums[size]=dict(initial=initial,matched=follow,export=full)
sums['restore']=totals([r for r in exp if r['trial']=='1'],'recovered','reused','sampled')
sums['pairs']=totals(pairs,'best_pair','samples','profiles','alone','actual_reloads')
for k in ('samples','profiles','alone'):
    sums['pairs'][k+'_wins']=sum(int(r['best_pair'])>int(r[k]) for r in pairs)
for codec in ('raw','blosc'):
    sub=[r for r in checks if r['codec']==codec]
    sums[codec]=section(sub,['vc','vc_repeat','native','fill'],2)
    sums[codec].update(totals([r for r in sub if r['trial']=='1'],'observed','inside_absent','nonzero_if_filled','complete'))
print(json.dumps(sums,indent=2,allow_nan=False))
