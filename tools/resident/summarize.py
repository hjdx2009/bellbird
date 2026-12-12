"""Summarize BellbirdPerf records without persisting logcat or echoing other lines."""
import math
import re
import sys
from collections import defaultdict

fields = 'chars open_us read1_us accepted1_us callback_us max_callback_us bytes total_us'.split()
groups = defaultdict(list)
stages = {
    "ar": "sentences b1 b2 b3 b4 prefill_ms talker_ms cp_ms",
    "qwen": "sentences vocoder_ms wall_ms first_pcm_ms",
    "qwen_bind": "bind_us",
    "vox": "sentences bind_us",
    "vox_ar": "prefill_ms ar_inclusive_ms",
    **dict.fromkeys(("frontend", "code2wav", "audiovae", "locdit", "resample", "sonic", "pcm_send"),
                    "calls total_us max_us"),
}
native = defaultdict(list)
for line in sys.stdin:
    row = dict(word.split('=', 1) for word in line.split() if '=' in word)
    stage = row.get('stage')
    if stage in stages:
        try:
            values = {k: float(row[k]) for k in stages[stage].split()}
        except (KeyError, ValueError):
            continue
        if all(math.isfinite(v) and v >= 0 for v in values.values()):
            backend = row.get("backend", "cpu")
            if re.fullmatch(r"[A-Za-z0-9_-]{1,32}", backend):
                native[stage, backend].append(values)
        continue
    if row.get('outcome') not in {'done', 'cancel', 'rejected', 'incomplete'}:
        continue
    try:
        data = {field: int(row[field]) for field in fields}
        rate = float(row['rate'])
    except (KeyError, ValueError):
        continue
    if 0.5 <= rate <= 2.5:
        groups[rate, row['outcome']].append(data)

if not groups and not native:
    sys.exit('No BellbirdPerf samples')
for (rate, outcome), rows in sorted(groups.items()):
    print(f'rate={rate} outcome={outcome} requests={len(rows)}')
    for field in fields:
        values = sorted(r[field] for r in rows if r[field] >= 0)
        n = len(values)
        if n:
            print(f'{field} n={n} p50={values[(n-1)//2]} p95={values[math.ceil(.95*n)-1]}')

# Native events can overlap. Never associate them by proximity in logcat.
for (stage, backend), rows in sorted(native.items()):
    print(f'stage={stage} backend={backend} events={len(rows)}')
    for field in stages[stage].split():
        values = sorted(r[field] for r in rows)
        n = len(values)
        if field in ('b1', 'b2', 'b3', 'b4'):
            print(f'{field} active_steps={sum(values):.0f}')
        else:
            print(f'{field} p50={values[(n-1)//2]} p95={values[math.ceil(.95*n)-1]}')
