"""Turn native LOSO results (results.jsonl from the validation kernel) into notebook/validation.json.

    python notebook/make_validation.py kaggle_val2/out/results.jsonl            # pick best on the main fold
    python notebook/make_validation.py kaggle_val2/out/results.jsonl --M 200 --bw 0.5 [--same_share 0]

Selection rule (stated in the notebook): the configuration with the highest native nNSE on the main fold (SSP3-7.0,
which, like SSP2-4.5, lies inside the training forcing range). Other folds are reported, not used for selection.
"""
import argparse, json, os

IDX = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
NAME = {'ssp126': 'SSP1-2.6', 'ssp370': 'SSP3-7.0', 'ssp585': 'SSP5-8.5'}

ap = argparse.ArgumentParser()
ap.add_argument('results')
ap.add_argument('--main', default='ssp370')
ap.add_argument('--M', type=int); ap.add_argument('--bw', type=float); ap.add_argument('--same_share', type=float)
ap.add_argument('--runtime_note', default=None, help='e.g. "about 3 h on a 4-core Kaggle CPU session"')
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validation.json'))
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.results) if l.strip()]
rows = [r for r in rows if r.get('grid', 'full') == 'full']
assert rows, 'no full-grid results'
key = lambda r: (r['M'], r['bw'], r.get('same_share', 0.0))
# keep the last result per (target, config) in case a run was repeated
uniq = {}
for r in rows:
    uniq[(r['target'],) + key(r)] = r
rows = list(uniq.values())

main = [r for r in rows if r['target'] == a.main]
if a.M is not None:
    cfg = (a.M, a.bw, a.same_share if a.same_share is not None else 0.0)
    how = f'set explicitly to M={cfg[0]}, b={cfg[1]} K, same-year share={cfg[2]}'
else:
    best = max(main, key=lambda r: r['score'])
    cfg = key(best)
    how = f'highest {NAME[a.main]} score among the {len(main)} configurations tested'

lines = ['| held-out scenario | M | kernel width b [K] | same-year share | native nNSE |', '|---|---|---|---|---|']
for r in sorted(rows, key=lambda r: (r['target'] != a.main, r['target'], key(r))):
    mark = ' **(selected)**' if key(r) == cfg else ''
    lines.append(f"| {NAME.get(r['target'], r['target'])} | {r['M']} | {r['bw']} | {r.get('same_share', 0.0)} | "
                 f"{r['score']:.4f}{mark} |")

sel = [r for r in rows if key(r) == cfg]
per = ['| index | ' + ' | '.join(NAME.get(r['target'], r['target']) for r in sel) + ' |',
       '|---|' + '---|' * len(sel)]
for k in IDX:
    per.append(f'| {k} | ' + ' | '.join(f"{r['per'][k]:.3f}" for r in sel) + ' |')

out = dict(M=cfg[0], bw=cfg[1], same_share=cfg[2],
           table_md='\n'.join(lines),
           per_index_md='**Per-index native nNSE of the selected configuration**\n\n' + '\n'.join(per),
           selection_note=f'**Selection rule:** {how}. The leaderboard was not used to choose any setting.',
           scores={NAME.get(r['target'], r['target']): round(r['score'], 4) for r in sel})
if a.runtime_note:
    out['runtime_note'] = a.runtime_note
json.dump(out, open(a.out, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('table_md', 'per_index_md')}, indent=1))
print(out['table_md'])
