#!/usr/bin/env python3
"""Independent saved-vector verification of the five-test manuscript export."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon


def verify(directory: Path) -> dict:
    data=json.loads((directory/'five-comparison-statistics.json').read_text())
    assert data['protocol']['bootstrap_resamples']==10000
    assert data['protocol']['bootstrap_seed']==20250806
    rows=[]; vectors=[]; results=[]
    for family in data['families']:
        assert len(family['contrasts'])==5 and family['planned_family_size']==5
        for row in family['contrasts']:
            a=[json.loads(s) for s in (directory/'inputs'/(row['new_run_id']+'.jsonl')).read_text().splitlines()]
            b=[json.loads(s) for s in (directory/'inputs'/(row['baseline_run_id']+'.jsonl')).read_text().splitlines()]
            ids=[r['query_id'] for r in a]
            assert len(ids)==len(set(ids))==3000 and ids==[r['query_id'] for r in b]
            assert hashlib.sha256(''.join(str(i)+'\n' for i in ids).encode()).hexdigest()==row['query_ids_fingerprint']
            values=[(x[row['metric']],y[row['metric']]) for x,y in zip(a,b)]
            assert all(type(v) in (float,int) and math.isfinite(v) for pair in values for v in pair)
            d=np.array([x-y for x,y in values]);vectors.append(d);rows.append(row)
            m=float(np.mean(d)); assert math.isclose(m,row['mean_new_minus_baseline'],abs_tol=1e-13)
            nonzero=sorted((abs(float(v)),float(v)>0) for v in d if v!=0)
            positive=negative=0.;i=0
            while i<len(nonzero):
                j=i+1
                while j<len(nonzero) and nonzero[j][0]==nonzero[i][0]:j+=1
                average_rank=((i+1)+j)/2
                positive+=average_rank*sum(sign for _,sign in nonzero[i:j])
                negative+=average_rank*sum(not sign for _,sign in nonzero[i:j]);i=j
            effect=(positive-negative)/(positive+negative) if nonzero else 0.
            assert math.isclose(effect,row['rank_biserial_new_minus_baseline'],abs_tol=1e-13)
            w=wilcoxon(d,alternative='two-sided',zero_method='wilcox',correction=False,method='auto') if nonzero else None
            p=float(w.pvalue) if w is not None else 1.
            assert p==row['raw_p']
            if w is not None: assert float(w.statistic)==min(positive,negative)
            assert row['raw_p_underflow']==(p==0)
            results.append({'dataset':family['dataset'],'id':row['id'],'pairing':'PASS','mean_difference':m,'rank_biserial':effect,'raw_p':p})
        pvalues=np.array([r['raw_p'] for r in family['contrasts']]);order=np.argsort(pvalues,kind='stable')
        adjusted=np.minimum(1,np.maximum.accumulate(pvalues[order]*np.arange(5,0,-1)))
        for index,value in zip(order,adjusted):assert value==family['contrasts'][int(index)]['holm_p']
    # Independently generate the same seeded sample indices once. All ten
    # contrasts have n=3000. Vectorized accumulation does not call bootstrap_ci.
    rng=random.Random(20250806); matrix=np.array(vectors); sample_means=[]
    for _ in range(10000):
        indices=np.fromiter((rng.randrange(3000) for _ in range(3000)),dtype=np.int32,count=3000)
        sample_means.append(matrix[:,indices].mean(axis=1))
    ordered=np.sort(np.array(sample_means),axis=0)
    for i,row in enumerate(rows):
        expected=row['bootstrap_ci_95_new_minus_baseline']; actual={'low':float(ordered[250,i]),'high':float(ordered[9749,i])}
        assert all(math.isclose(actual[k],expected[k],rel_tol=0,abs_tol=1e-13) for k in actual)
        results[i]['bootstrap_ci_95']=actual;results[i]['all_checks']='PASS'
    return {'status':'PASS','contrasts':results,'resamples':10000,'bootstrap_seed':20250806,'method':'Direct SciPy two-sided Wilcoxon; separately implemented average tied ranks and NumPy Holm; independent Random.randrange sample-index generation and NumPy means/percentile selection, tolerance 1e-13.','no_inference':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('statistics',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=verify(a.statistics)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result['status'])
