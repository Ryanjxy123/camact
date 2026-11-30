"""Strict confirmed sums over the shared physical-request reconciliation.

The shared collector preserves each reported field, including inconsistent
triples. This experiment adds an explicit raw-field view and restricts its
confirmed sums to complete arithmetic-consistent triples. No original ledger
or response is repaired, and unknown consumption is never estimated.
"""
from collections import defaultdict
from pathlib import Path

def read_lines(path):
    import json
    if not Path(path).exists():return []
    rows=[]
    for line in Path(path).read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:pass
    return rows

from harness.hipporag2.common import write


def collect(root,output=None):
    from harness.hipporag2.usage import collect as shared_collect
    result=shared_collect(root)
    by_role=defaultdict(list)
    for ledger in result['ledger_paths']:
        latest={r['http_attempt_id']:r for r in read_lines(ledger) if r.get('http_attempt_id')}
        for row in latest.values():
            by_role[row.get('phase','unknown')+'/'+row.get('model_role','unknown')].append(row)
    fields=('input_tokens','output_tokens','total_tokens')
    for name,group in result['groups'].items():
        rows=by_role[name]
        confirmed=[r for r in rows if all(type(r.get(f)) is int and r[f]>=0 for f in fields)
            and r['input_tokens']+r['output_tokens']==r['total_tokens']]
        group['confirmed_usage_requests']=len(confirmed)
        group['unknown_usage_requests']=len(rows)-len(confirmed)
        group['provider_field_mismatch_requests']=sum(all(type(r.get(f)) is int for f in fields)
            and r['input_tokens']+r['output_tokens']!=r['total_tokens'] for r in rows)
        for field in fields:
            group['provider_reported_'+field]=sum(r[field] for r in rows if type(r.get(field)) is int)
            group['confirmed_'+field]=sum(r[field] for r in confirmed)
            group[field]=group['confirmed_'+field] if not group['unknown_usage_requests'] else None
    result['confirmed_policy']='Only complete nonnegative integer triples with input + output = total'
    result['provider_original_fields_preserved']=True
    if output:write(output,result)
    return result
