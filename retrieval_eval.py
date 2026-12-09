"""Offline retrieval ranking evaluation against explicit relevance judgments."""
import argparse
import json
import math
from pathlib import Path


def _ids(values, label):
    if not isinstance(values, list) or len(values) > 10000:
        raise ValueError(f'{label}: expected bounded list')
    if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in values):
        raise ValueError(f'{label}: invalid identifier')
    if len(set(values)) != len(values):
        raise ValueError(f'{label}: duplicate identifier')
    return values


def evaluate(cases, k=5):
    if type(k) is not int or not 1 <= k <= 1000:
        raise ValueError('k must be an integer in 1..1000')
    if not isinstance(cases, list) or not 1 <= len(cases) <= 10000:
        raise ValueError('expected 1..10000 cases')
    output, seen = [], set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {'query_id', 'ranked_ids', 'relevant_ids'}:
            raise ValueError('invalid case fields')
        q = _ids([case['query_id']], 'query_id')[0]
        if q in seen:
            raise ValueError('duplicate query_id')
        seen.add(q)
        ranked = _ids(case['ranked_ids'], 'ranked_ids')
        relevant = set(_ids(case['relevant_ids'], 'relevant_ids'))
        top = ranked[:k]
        hits = [int(doc in relevant) for doc in top]
        if relevant:
            dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
            idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
            rr = next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
            output.append(dict(query_id=q, answerable=True, precision_at_k=sum(hits)/k,
                               recall_at_k=sum(hits)/len(relevant), reciprocal_rank_at_k=rr,
                               ndcg_at_k=dcg/idcg, abstained=not ranked))
        else:
            output.append(dict(query_id=q, answerable=False, precision_at_k=None,
                               recall_at_k=None, reciprocal_rank_at_k=None,
                               ndcg_at_k=None, abstained=not ranked))
    answerable = [r for r in output if r['answerable']]
    unanswerable = [r for r in output if not r['answerable']]
    metrics = {m: sum(r[m] for r in answerable)/len(answerable) if answerable else None
               for m in ('precision_at_k', 'recall_at_k', 'reciprocal_rank_at_k', 'ndcg_at_k')}
    metrics['unanswerable_abstention_rate'] = (sum(r['abstained'] for r in unanswerable)/len(unanswerable)
                                                if unanswerable else None)
    return dict(k=k, cases=len(output), answerable_cases=len(answerable),
                unanswerable_cases=len(unanswerable), macro=metrics, per_query=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--k', type=int, default=5)
    args = parser.parse_args()
    try:
        if not args.input.is_file():
            raise ValueError('input must be a regular file')
        with args.input.open('rb') as f:
            data = f.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError('input too large')
        print(json.dumps(evaluate(json.loads(data), args.k), indent=2, allow_nan=False))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f'Evaluation failed: {type(exc).__name__}\n')


if __name__ == '__main__':
    main()
