"""Recalculate the label agreement in results.json from the published label points.

Run from this directory with any Python 3.11 or newer: python3 -I -B evaluate_labels.py
"""
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
COLUMNS = (('p_two_dimensional', 'stock'), ('p_per_depth', 'masked'), ('p_restored', 'reference'))


def auc(ink, p):
    """Pairwise ROC AUC with half credit for ties."""
    pos = [v for v, k in zip(p, ink) if k]
    neg = sorted(v for v, k in zip(p, ink) if not k)
    if not pos or not neg:
        return None
    from bisect import bisect_left, bisect_right
    wins = sum(bisect_left(neg, v) + bisect_right(neg, v) for v in pos)
    return wins / (2 * len(pos) * len(neg))


def main():
    with (HERE / 'label_points.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    stored = json.loads((HERE.parent / 'results.json').read_text(encoding='utf-8'))
    print('field  n    ink/background  blocks  method      AUC     Brier')
    for field in ('w00', 'w060'):
        sel = [r for r in rows if r['field'] == field]
        ink = [r['ink'] == '1' for r in sel]
        lab = stored[field]['labels']
        assert (len(sel), sum(ink), len({r['block'] for r in sel})) == (lab['n'], lab['ink'], lab['blocks']), field
        for column, key in COLUMNS:
            p = [float(r[column]) for r in sel]
            assert all(0 <= v <= 1 for v in p), (field, column)
            a = auc(ink, p)
            b = sum((v - k) ** 2 for v, k in zip(p, ink)) / len(p)
            assert abs(a - lab['auc'][key]) < 1e-12 and abs(b - lab['brier'][key]) < 1e-8, (field, key)
            print(f'{field:6s} {len(sel):3d}  {sum(ink):3d}/{len(sel) - sum(ink):<3d}         '
                  f'{len({r["block"] for r in sel}):3d}     {key:10s}  {a:.4f}  {b:.4f}')
    print('PASS  The label points reproduce the AUC and Brier scores in results.json.')


if __name__ == '__main__':
    main()
