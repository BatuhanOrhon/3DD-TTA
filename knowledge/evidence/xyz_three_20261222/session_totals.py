"""Rebuild final, single-corruption and cumulative accuracy from integer counts."""
from .compare import ARMS, HEADS, HERE, KINDS, SETS, counts, csv_bytes, read


def rows():
    scores, _ = counts()
    noisy = KINDS[1:]
    groups = {'all15': noisy, 'without_background': tuple(k for k in noisy if k != 'background')}
    groups.update({k: (k,) for k in KINDS})
    groups.update({'through_' + k: noisy[:n] for n, k in enumerate(noisy[1:-1], 2)})
    scopes = {'all5': HEADS, 'paired2': HEADS[:2], 'new3': HEADS[2:]}
    scopes.update({h: (h,) for h in HEADS})
    for ds, (n, _) in SETS.items():
        for path in (HERE.parent/'paired_final_20261220', HERE):
            for r in read(path/(ds + '_per_corruption.csv')):
                if r['group'] == 'original' and r['method'] in ARMS:
                    assert r['dataset'] == ds and int(r['n']) == n and r['seed'] == '0'
                    clean = scores.setdefault((ds, r['head'], 'original'), {})
                    assert r['method'] not in clean and 0 <= int(r['correct']) <= n
                    clean[r['method']] = int(r['correct'])
        for scope, heads in scopes.items():
            for group, kinds in groups.items():
                parts = [scores[ds, h, k] for h in heads for k in kinds]
                total = len(parts) * n
                row = dict(dataset=ds, scope=scope, group=group, models=len(heads),
                           conditions=len(kinds), n_per_method=total)
                for m in ARMS:
                    # A pooled clean control is unavailable if any head lacks that measurement.
                    if group == 'original' and m in ('CF30', 'D') and any(m not in a for a in parts):
                        assert any(h in HEADS[2:] for h in heads)
                        row[m + '_correct'] = row[m + '_pct'] = None
                    else:
                        hits = sum(a[m] for a in parts)
                        row[m + '_correct'] = hits
                        row[m + '_pct'] = round(100 * hits / total, 6)
                yield row


if __name__ == '__main__':
    (HERE/'session_totals.csv').write_bytes(csv_bytes(list(rows())))
