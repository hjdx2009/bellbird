"""Summarize BellbirdPerf records without persisting logcat or echoing other lines."""
import math
import sys
from collections import defaultdict

fields = 'chars open_us read1_us accepted1_us callback_us max_callback_us bytes total_us'.split()
groups = defaultdict(list)
for line in sys.stdin:
    row = dict(word.split('=', 1) for word in line.split() if '=' in word)
    if row.get('outcome') not in {'done', 'cancel', 'rejected', 'incomplete'}:
        continue
    try:
        data = {field: int(row[field]) for field in fields}
        rate = float(row['rate'])
    except (KeyError, ValueError):
        continue
    if 0.5 <= rate <= 2.5:
        groups[rate, row['outcome']].append(data)

if not groups:
    sys.exit('No BellbirdPerf samples')
for (rate, outcome), rows in sorted(groups.items()):
    print(f'rate={rate} outcome={outcome} requests={len(rows)}')
    for field in fields:
        values = sorted(r[field] for r in rows if r[field] >= 0)
        n = len(values)
        if n:
            print(f'{field} n={n} p50={values[(n-1)//2]} p95={values[math.ceil(.95*n)-1]}')
