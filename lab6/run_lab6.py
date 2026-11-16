"""Run Lab 6 Step 8-10 experiments after testing lab6.py, one stage at a time.

Stages:
  baseline   D5-D7: first-three-means EM initialization
  starts     D8-D9: five random starts; requires a written prediction
  order      D11-D12: nine-to-one merge-based MDL order estimation

The dataset is always loaded; it is NEVER regenerated here.
"""

import argparse
import csv
import json
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import lab6

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT/'outputs'
OUT_DATA=OUTPUTS/'experiments'


def start_model(Y, M, initial_means):
    return (np.full(M,1/M), np.array(initial_means,dtype=np.float64,copy=True),
            np.repeat(np.eye(Y.shape[1])[None],M,axis=0))


def save_plot(fig, name):
    fig.savefig(OUTPUTS/name,dpi=200,bbox_inches='tight')
    plt.close(fig)


def plot_labels(Y, labels, means, name, title):
    fig,ax=plt.subplots(figsize=(6.6,4.8))
    for m in range(len(means)):
        c=Y[labels==m]
        ax.scatter(c[:,0],c[:,1],s=12,alpha=.7,label=f'Cluster {m}')
    ax.scatter(means[:,0],means[:,1],s=140,marker='x',linewidths=2,c='black',label='Means')
    ax.set(xlabel='$y_1$',ylabel='$y_2$',title=title)
    ax.set_aspect('equal',adjustable='box'); ax.legend(fontsize=8)
    save_plot(fig,name)


def get_mapping(mu, true_mu):
    M=len(mu)
    perm=min(permutations(range(M)),key=lambda t:sum(np.linalg.norm(mu[i]-true_mu[t[i]]) for i in range(M)))
    return np.array(perm,dtype=int)


def fitted(Y,initial,num_iter=20):
    w,mu,R,h=lab6.run_em(Y,*initial,num_iter)
    P=lab6.e_step(Y,w,mu,R)
    return {'weights':w,'means':mu,'covariances':R,'history':np.array(h),
            'labels':np.argmax(P,axis=1)}


def baseline(Y,labels,truew,truemu,trueR):
    r=fitted(Y,start_model(Y,3,Y[:3]))
    np.savez_compressed(OUT_DATA/'baseline.npz',**r)
    costs=-r['history']
    fig,ax=plt.subplots(figsize=(6.5,3.7)); ax.plot(range(1,21),costs[1:],'o-',ms=3)
    ax.set(xlabel='EM iteration',ylabel='Negative log likelihood',title='D5: first-three-sample initialization')
    ax.grid(alpha=.25); save_plot(fig,'D5_cost.png')
    mapping=get_mapping(r['means'],truemu)
    matched=np.array([mapping[i] for i in r['labels']])
    error=float(np.mean(matched!=labels))
    plot_labels(Y,r['labels'],r['means'],'D7_assignments.png',f'D7: EM labels (disagreement {error:.1%})')
    lines=[]
    for est_id,true_id in enumerate(mapping):
        lines.append({'estimated_component':int(est_id),'true_component':int(true_id),
                      'estimated_weight':float(r['weights'][est_id]),'true_weight':float(truew[true_id]),
                      'estimated_mean':r['means'][est_id].tolist(),'true_mean':truemu[true_id].tolist(),
                      'estimated_covariance':r['covariances'][est_id].tolist(),
                      'true_covariance':trueR[true_id].tolist()})
    (OUTPUTS/'D6_parameter_comparison.json').write_text(json.dumps(lines,indent=2)+'\n')
    (OUTPUTS/'D7_disagreement.json').write_text(json.dumps({'disagreement_fraction':error,'label_mapping':mapping.tolist()},indent=2)+'\n')
    print(f'D5: cost iteration 19={costs[19]:.5f}, 20={costs[20]:.5f}; difference={costs[20]-costs[19]:.7f}')
    print(f'D7: disagreement after optimal label matching = {error:.4%}')


def starts(Y,labels,truemu):
    pred=ROOT/'prediction_step9.txt'
    if not pred.exists():
        raise RuntimeError('Create prediction_step9.txt before running the random-start experiment.')
    original = pred.read_text().split('AFTER THE EXPERIMENT:')[0]
    if '[write here' in original.lower() or 'my original prediction:' not in original.lower() or not original.split('MY ORIGINAL PREDICTION:')[-1].strip():
        raise RuntimeError('Record your prediction in prediction_step9.txt before running Step 9. Include the line "Prediction: ...".')
    base=np.load(OUT_DATA/'baseline.npz')
    fig,ax=plt.subplots(figsize=(6.6,4.2))
    ax.plot(range(1,21),-base['history'][1:],label='Step 8 baseline',linewidth=2)
    rows=[{'start':'Step 8 baseline','final_cost':float(-base['history'][-1])}]
    for seed in range(5):
        indices=np.random.default_rng(seed).choice(len(Y),size=3,replace=False)
        r=fitted(Y,start_model(Y,3,Y[indices]))
        np.savez_compressed(OUT_DATA/f'start_{seed}.npz',**r)
        c=-r['history'][1:]
        ax.plot(range(1,21),c,label=f'Seed {seed}')
        rows.append({'start':f'seed {seed}','final_cost':float(c[-1])})
        mapping=get_mapping(r['means'],truemu)
        mismatch=float(np.mean(np.array([mapping[i] for i in r['labels']])!=labels))
        plot_labels(Y,r['labels'],r['means'],f'D9_start_{seed}.png',
                    f'D9: seed {seed}, final cost {c[-1]:.2f}, mismatch {mismatch:.1%}')
    ax.set(xlabel='EM iteration',ylabel='Negative log likelihood',title='D8: EM initialization comparison')
    ax.grid(alpha=.25); ax.legend(fontsize=8); save_plot(fig,'D8_cost_curves.png')
    with (OUTPUTS/'D8_final_costs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['start','final_cost']);writer.writeheader();writer.writerows(rows)
    print('D8: final costs:',rows)


def order(Y):
    models,trace=lab6.estimate_order(Y,9,Y[:9],20)
    fig,ax=plt.subplots(figsize=(7,4.3))
    x=[v['iteration'] for v in trace]
    vals=[v['mdl'] for v in trace]
    ax.plot(x,vals,'-',linewidth=1.2)
    merges=[v for v in trace if v['event']=='merge']
    ax.scatter([v['iteration'] for v in merges],[v['mdl'] for v in merges],marker='x',c='red',label='After merge')
    ax.set(xlabel='Cumulative EM iterations',ylabel='MDL',title='D11: merge-based MDL search')
    ax.grid(alpha=.2);ax.legend();save_plot(fig,'D11_mdl_trace.png')
    orders=sorted(models)
    scores=[models[m]['mdl'] for m in orders]
    chosen=orders[int(np.argmin(scores))]
    fig,ax=plt.subplots(figsize=(5.8,3.8));ax.plot(orders,scores,'o-')
    ax.scatter([chosen],[min(scores)],s=85,c='red',label=f'Best M={chosen}')
    ax.set(xlabel='Number of components M',ylabel='Final MDL',xticks=orders,title='D12: choosing model order')
    ax.grid(alpha=.2);ax.legend();save_plot(fig,'D12_mdl_by_order.png')
    data={'best_order':int(chosen),'mdl_by_order':{str(m):float(models[m]['mdl']) for m in orders},
          'cost_at_M3':float(-models[3]['log_likelihood_history'][-1]),'true_order':3}
    (OUTPUTS/'D12_model_order.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUTPUTS/'D11_mdl_trace.json').write_text(json.dumps(trace,indent=2)+'\n')
    print(f'D12: selected order={chosen} (true order=3), cost at M=3={data["cost_at_M3"]:.5f}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['baseline','starts','order','all'])
    args=parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    OUT_DATA.mkdir(exist_ok=True)
    with np.load(ROOT/'data/mixture.npz') as dat:
        Y,labels,tw,tm,tR=(dat[k] for k in ('Y','labels','true_weights','true_means','true_covariances'))
    if args.stage in ('baseline','all'):
        baseline(Y,labels,tw,tm,tR)
    if args.stage in ('starts','all'):
        if not (OUT_DATA/'baseline.npz').exists():
            raise RuntimeError('Run --stage baseline first')
        starts(Y,labels,tm)
    if args.stage in ('order','all'):
        order(Y)


if __name__=='__main__':
    main()
