"""Extra independent checks for D10's mdl, merge_closest, and estimate_order.

Run after the four original Step 7 function checks pass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import lab6

ROOT = Path(__file__).resolve().parent


def check_mdl(Y):
    N, p = Y.shape
    weights = np.array([0.25, 0.75])
    means = np.array([[-2.0, -2.0], [2.0, 2.0]])
    covs = np.repeat(np.eye(p)[None], 2, axis=0)
    observed = lab6.mdl(Y, weights, means, covs)
    L = 2 * (1 + p + p * (p + 1) / 2) - 1
    expected = -lab6.log_likelihood(Y, weights, means, covs) + (L / 2) * np.log(N * p)
    np.testing.assert_allclose(observed, expected, atol=1e-10)
    return {'observed_mdl': float(observed), 'expected_mdl': float(expected),
            'absolute_error': float(abs(observed - expected)), 'parameter_count': int(L)}


def check_merge(Y):
    weights = np.array([0.4, 0.3, 0.3])
    means = np.array([[0.0, 0.0], [0.1, 0.0], [10., 10.]])
    covs = np.array([[[1.,0.],[0.,1.]], [[1.,0.],[0.,1.]], [[2.,0.],[0.,2.]]])
    old_mean = weights @ means
    old_second = np.einsum('m,mij->ij',weights,covs) + np.einsum('m,mi,mj->ij', weights,means,means)
    w, mu, R = lab6.merge_closest(Y,weights,means,covs)
    assert w.shape == (2,) and mu.shape == (2, 2) and R.shape == (2, 2, 2)
    np.testing.assert_allclose(w.sum(),1.0,atol=1e-12)
    np.testing.assert_allclose(w @ mu,old_mean,atol=1e-12)
    new_second = np.einsum('m,mij->ij',w,R)+np.einsum('m,mi,mj->ij',w,mu,mu)
    np.testing.assert_allclose(new_second,old_second,atol=1e-12)
    # The nearby pair must merge; the distant cluster stays untouched.
    np.testing.assert_allclose(w, [0.7,0.3], atol=1e-12)
    np.testing.assert_allclose(mu[1],means[2],atol=1e-12)
    np.testing.assert_allclose(R[1],covs[2],atol=1e-12)
    assert np.linalg.eigvalsh(R).min()>0
    return {'result_weights': w.tolist(), 'mean_moment_max_error': float(np.max(abs(w @ mu-old_mean))),
            'second_moment_max_error': float(np.max(abs(new_second-old_second))),
            'smallest_eigenvalue': float(np.linalg.eigvalsh(R).min()),
            'merged_pair': [0,1]}


def check_order(Y):
    max_order, niter = 9, 20
    models, trace = lab6.estimate_order(Y,max_order,Y[:max_order],niter)
    assert set(models) == set(range(1,max_order+1))
    assert len(trace) == 1+max_order*niter+(max_order-1)
    assert sum(t['event']=='merge' for t in trace) == max_order-1
    assert trace[-1]['iteration']==max_order*niter
    for M in range(1,max_order+1):
        r=models[M]
        assert len(r['weights'])==M and len(r['log_likelihood_history'])==niter+1
        np.testing.assert_allclose(sum(r['weights']),1,atol=1e-12)
        assert np.linalg.eigvalsh(r['covariances']).min()>0
        # Stored score must match directly recomputed MDL.
        np.testing.assert_allclose(r['mdl'], lab6.mdl(Y,r['weights'],r['means'],r['covariances']),atol=1e-9)
        changes = np.diff(r['log_likelihood_history'])
        assert changes.min() >= -1e-7
    for k in range(1,len(trace)):
        assert trace[k]['iteration']>=trace[k-1]['iteration']
        if trace[k]['event']=='merge':
            assert trace[k]['iteration']==trace[k-1]['iteration']
            assert trace[k]['order']==trace[k-1]['order']-1
    best = min(models,key=lambda M:models[M]['mdl'])
    return {'orders_tested': sorted(models), 'best_order': int(best),
            'mdl_by_order': {str(M):float(models[M]['mdl']) for M in sorted(models)},
            'number_of_em_updates': max_order*niter,
            'number_of_merge_events': max_order-1,
            'number_of_trace_points': len(trace)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--function',choices=['mdl','merge_closest','estimate_order','all'],required=True)
    args=parser.parse_args()
    with np.load(ROOT/'data/mixture.npz') as data:
        Y=data['Y']
    output=ROOT/'outputs'; output.mkdir(exist_ok=True)
    fns={'mdl':check_mdl,'merge_closest':check_merge,'estimate_order':check_order}
    selection=fns if args.function=='all' else [args.function]
    for name in selection:
        result=fns[name](Y)
        print(f'{name}: PASS')
        print(json.dumps(result,indent=2))
        (output/f'D10_{name}_check.json').write_text(json.dumps(result,indent=2)+'\n')
    if args.function=='all':
        print('ALL THREE D10 CHECK GROUPS PASSED')


if __name__=='__main__':
    main()
