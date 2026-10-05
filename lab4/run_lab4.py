"""Lab 4 experiment driver. Run --stage checks first; see README.md.

The submission is lab4.py. This driver saves figures/evidence in outputs/ and
uses the identical seed-0 noisy input for all six runs. No measured curve or
parameter is edited to force an expected result.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import lab3
import lab4 as m
from check_lab4 import run_checks

RUNS = {
    'R1': {'prior': 'Gaussian MRF', 'T': 100.0, 'sigma_x': .036},
    'R2': {'prior': 'QGGMRF',      'T': 1.0,   'sigma_x': .020},
    'R3': {'prior': 'QGGMRF',      'T': 1.0,   'sigma_x': .010},
    'R4': {'prior': 'QGGMRF',      'T': 1.0,   'sigma_x': .040},
    'R5': {'prior': 'Gaussian MRF', 'T': 100.0, 'sigma_x': .018},
    'R6': {'prior': 'Gaussian MRF', 'T': 100.0, 'sigma_x': .072},
}
SIGMA_W, P, Q, NITERS, OMEGA = .02, 2.0, 1.2, 50, 1.0


def json_save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locate_data(root, folder):
    """Prefer explicit folder, then this folder, then sibling lab3."""
    candidates = [Path(folder).expanduser().resolve()] if folder else [root, root.parent/'lab3']
    for base in candidates:
        image = base/'kodim23.pgm'
        kernel = base/'levin09_kernels'/'levin09_kernel1.txt'
        if image.is_file() and kernel.is_file():
            return image,kernel
    raise FileNotFoundError('Need kodim23.pgm and levin09_kernels/levin09_kernel1.txt '
                            'here, in ../lab3, or under --data-dir FOLDER. See README.md.')


def figure_bytes(fig):
    b=io.BytesIO()
    fig.savefig(b,format='png',dpi=180)
    plt.close(fig)
    b.seek(0)
    return Image.open(b).convert('RGB').copy()


def image_panel(x, title, square=False):
    """One image on its own axes. Clip only the display copy."""
    size = (4.6,4.6) if square else (6.4,4.8)
    fig, ax=plt.subplots(figsize=size,layout='constrained')
    ax.imshow(x.detach().cpu().clamp(0,1).numpy(),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    ax.set_title(title,fontsize=11)
    ax.set_axis_off()
    return figure_bytes(fig)


def panel_grid(panels,path,columns):
    """Join separately rendered image panels without resampling the data."""
    w,h=panels[0].size
    if any(panel.size!=(w,h) for panel in panels):
        raise ValueError('Panel sizes differ.')
    canvas=Image.new('RGB',(columns*w,math.ceil(len(panels)/columns)*h),'white')
    for i,panel in enumerate(panels):
        canvas.paste(panel,((i%columns)*w,(i//columns)*h))
    canvas.save(path,dpi=(180,180))


def save_curve(values,path,title):
    fig,ax=plt.subplots(figsize=(6.6,4.2),layout='constrained')
    ax.plot(np.arange(len(values)),values)
    ax.set_xlabel('Iteration n')
    ax.set_ylabel('True MAP cost f(x)')
    ax.set_title(title)
    ax.grid(True,alpha=.25)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def shape_plots(out):
    sx,T=.2,1.0
    d=torch.linspace(-.3,.3,1201,dtype=torch.float64)
    potential=m.rho(d,sx,P,Q,T).numpy()
    influence=m.rho_prime(d,sx,P,Q,T).numpy()
    for quantity,gauss,non_gauss,ylabel in (
        ('potentials',d.square().numpy()/(2*sx**2),potential,r'$\rho(\Delta)$'),
        ('influence',d.numpy()/sx**2,influence,r"$\rho'(\Delta)$")):
        fig,ax=plt.subplots(figsize=(6.6,4.2),layout='constrained')
        ax.plot(d.numpy(),gauss,label='Quadratic (equation 2)')
        ax.plot(d.numpy(),non_gauss,label='QGGMRF (T=1)')
        ax.set_xlabel(r'$\Delta$'); ax.set_ylabel(ylabel)
        ax.set_title(r'$p=2,\ q=1.2,\ T=1,\ \sigma_x=0.2$')
        ax.legend(); ax.grid(True,alpha=.25)
        fig.savefig(out/f'D1_{quantity}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,4.2),layout='constrained')
    ax.plot(d.numpy(),potential,label='QGGMRF potential')
    for t in (.02,.15):
        point=d.new_tensor(t)
        coef=m.rho_prime(point,sx,P,Q,T)/(2*point)
        s=coef*(d.square()-point.square())+m.rho(point,sx,P,Q,T)
        ax.plot(d.numpy(),s.numpy(),linestyle='--',label=f'Surrogate at +/-{t}')
        contacts=d.new_tensor([-t,t])
        ax.scatter(contacts.numpy(),m.rho(contacts,sx,P,Q,T).numpy(),s=35,zorder=5)
    ax.set_xlabel(r'$\Delta$'); ax.set_ylabel('Potential / touching surrogate')
    ax.set_title('Symmetric quadratic surrogates')
    ax.grid(True,alpha=.25); ax.legend()
    fig.savefig(out/'D3_surrogates.png',dpi=180); plt.close(fig)
    json_save(out/'shape_plot_settings.json',{'p':P,'q':Q,'T':T,'sigma_x':sx,
        'delta_range':[-.3,.3],'touch_points':[.02,.15],
        'gaussian_comparison':'Exact equation (2), only for D1; not a reconstruction switch.'})
    print('Saved D1_potentials.png, D1_influence.png, D3_surrogates.png.',flush=True)


def monotonicity(costs):
    c=np.asarray(costs,dtype=np.float64)
    changes=np.diff(c)
    if not np.isfinite(c).all():
        raise FloatingPointError('Nonfinite cost trace.')
    tolerance=64*np.finfo(float).eps*np.maximum(1,np.abs(c[:-1]))
    return {'initial_cost':float(c[0]),'final_cost':float(c[-1]),
        'strictly_decreased_every_update':bool(np.all(changes<0)),
        'nonincreasing_every_update':bool(np.all(changes<=0)),
        'largest_cost_increment':float(changes.max()),
        'raw_increase_count':int(np.sum(changes>0)),
        'increases_beyond_roundoff':int(np.sum(changes>tolerance)),
        'cost_history_length':len(costs)}


def run_one(name,xtrue,y,a,out,stamp,force=False):
    cfg=RUNS[name]
    meta=out/'runs'/f'{name}.json'; tensor=out/'runs'/f'{name}.pt'
    if meta.exists() and tensor.exists() and not force:
        old=json.loads(meta.read_text())
        if old.get('fingerprint')!=stamp or old.get('parameters')!=cfg:
            raise RuntimeError(f'{name} cache is from different code/data/settings. '
                               'Use a new --output-dir or rerun with --force.')
        print(f'{name}: using completed, matching run (not rerunning).',flush=True)
        result=old
    else:
        print(f'{name}: {cfg["prior"]}, T={cfg["T"]:g}, sigma_x={cfg["sigma_x"]:g}; '
              f'{NITERS} updates, please wait...',flush=True)
        start=time.perf_counter()
        x,costs=m.reconstruct(y,a,SIGMA_W,cfg['sigma_x'],P,Q,cfg['T'],NITERS,OMEGA)
        elapsed=time.perf_counter()-start
        mono=monotonicity(costs)
        result={'run':name,'parameters':cfg,'fingerprint':stamp,
            'final_true_cost':costs[-1],'rmse':((x-xtrue).square().mean().sqrt()).item(),
            'seconds':elapsed,'cost_history':costs,'monotonicity':mono}
        torch.save({'x':x.detach().cpu()},tensor)
        json_save(meta,result)
        print(f'  final cost={costs[-1]:.9g}; RMSE={result["rmse"]:.8f}; '
              f'time={elapsed:.3f}s; largest cost change={mono["largest_cost_increment"]:.6g}',flush=True)
    if result['monotonicity']['increases_beyond_roundoff']:
        raise RuntimeError(f'{name}: true cost increased. The saved trace is unchanged. '
                           'Stop and inspect the code; no backtracking was applied.')
    if name=='R2':
        save_curve(result['cost_history'],out/'D5_true_cost.png','R2: baseline QGGMRF')
        json_save(out/'D5_monotonicity.json',result['monotonicity'])
        print('  D5:',result['monotonicity'],flush=True)
    return result


def load_completed(out,stamp):
    info={}; reconstructed={}
    for name in RUNS:
        meta=out/'runs'/f'{name}.json'; tensor=out/'runs'/f'{name}.pt'
        if not meta.exists() or not tensor.exists():
            raise FileNotFoundError(f'Missing {name}. Run --stage runs first.')
        row=json.loads(meta.read_text())
        if row.get('fingerprint')!=stamp or row.get('parameters')!=RUNS[name]:
            raise RuntimeError(f'{name} has a different fingerprint; rerun in a fresh output directory.')
        if row['monotonicity']['increases_beyond_roundoff']:
            raise RuntimeError(f'{name} failed the monotonicity check.')
        info[name]=row
        reconstructed[name]=torch.load(tensor,map_location='cpu',weights_only=True)['x']
    return info,reconstructed


def result_figures(xtrue,y,out,stamp,crop_row,crop_col,profile_row):
    info,images=load_completed(out,stamp)
    r,c=crop_row,crop_col
    if not (0<=r<=xtrue.shape[0]-128 and 0<=c<=xtrue.shape[1]-128):
        raise ValueError('Crop must fit inside the image and be exactly 128x128.')
    if not r<=profile_row<r+128:
        raise ValueError('--profile-row must lie inside the crop (global row index).')
    coord={'indexing':'zero-based, row/column; slice ends EXCLUDED',
           'row_start':r,'row_end_exclusive':r+128,'col_start':c,'col_end_exclusive':c+128,
           'shape':[128,128],'profile_row_global':profile_row,'profile_row_in_crop':profile_row-r}
    json_save(out/'crop_coordinates.json',coord)
    crop=lambda z: z[r:r+128,c:c+128]
    named=[('Clean image',xtrue),('Blurred noisy input',y),
           ('R1: Gaussian MRF',images['R1']),('R2: QGGMRF',images['R2'])]
    panel_grid([image_panel(z,title) for title,z in named],out/'D6_full_images.png',2)
    panel_grid([image_panel(crop(z),title+f'\nrows {r}:{r+128}, cols {c}:{c+128}',True)
                for title,z in named],out/'D6_crops.png',2)
    fig,ax=plt.subplots(figsize=(7.3,4.3),layout='constrained')
    cols=np.arange(c,c+128)
    for label,z in [('Clean',xtrue),('R1 Gaussian MRF',images['R1']),('R2 QGGMRF',images['R2'])]:
        ax.plot(cols,z[profile_row,c:c+128].numpy(),label=label)
    ax.set_xlabel('Global column index'); ax.set_ylabel('Pixel value')
    ax.set_title(f'Horizontal edge profile: row {profile_row}')
    ax.legend(); ax.grid(True,alpha=.25)
    fig.savefig(out/'D7_edge_profile.png',dpi=180); plt.close(fig)
    np.savetxt(out/'D7_edge_profile.csv',np.column_stack([cols,xtrue[profile_row,c:c+128].numpy(),
        images['R1'][profile_row,c:c+128].numpy(),images['R2'][profile_row,c:c+128].numpy()]),
        delimiter=',',header='column,clean,R1,R2',comments='')
    for tag,names in [('QGGMRF',('R3','R2','R4')),('Gaussian',('R5','R1','R6'))]:
        panels=[image_panel(crop(images[n]),
            f'{n}: sigma_x={RUNS[n]["sigma_x"]:.3f}\nFull-image RMSE={info[n]["rmse"]:.6f}',True)
                for n in names]
        panel_grid(panels,out/f'D8_{tag}_crops.png',3)
    weights=m.surrogate_weights(images['R2'],.020,P,Q,1).sum(0)
    vmin,vmax=weights.min().item(),weights.max().item()
    fig,ax=plt.subplots(figsize=(7.2,4.9),layout='constrained')
    artist=ax.imshow(weights.numpy(),cmap='gray',vmin=vmin,vmax=vmax,interpolation='nearest')
    ax.set_title(f'R2: sum of final surrogate weights\nLinear range [{vmin:.3f}, {vmax:.3f}]')
    ax.set_axis_off(); fig.colorbar(artist,ax=ax,label='Sum of weights',fraction=.046,pad=.04)
    fig.savefig(out/'D9_weight_sum.png',dpi=180); plt.close(fig)
    torch.save({'weight_sum':weights},out/'D9_weight_sum.pt')
    json_save(out/'D9_display_range.json',{'vmin':vmin,'vmax':vmax,'scale':'linear',
        'colormap':'gray','image':'full final R2 reconstruction','weights_recomputed_at_final_image':True})
    rows=[]
    for n in RUNS:
        row={'run':n,**RUNS[n], 'final_true_cost':info[n]['final_true_cost'],
             'rmse':info[n]['rmse'],'seconds':info[n]['seconds']}
        rows.append(row)
    with (out/'D10_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    json_save(out/'D10_results.json',rows)
    lines=[r'\begin{tabular}{llrrrrr}',r'\hline',
           r'Run & Prior & $T$ & $\sigma_x$ & Final cost & RMSE & Time (s) \\',r'\hline']
    for row in rows:
        lines.append(f'{row["run"]} & {row["prior"]} & {row["T"]:g} & {row["sigma_x"]:.3f} & '
                     f'{row["final_true_cost"]:.3f} & {row["rmse"]:.6f} & {row["seconds"]:.3f} '+r'\\')
    lines.extend([r'\hline',r'\end{tabular}'])
    (out/'D10_table.tex').write_text('\n'.join(lines)+'\n')
    best_q=min(('R2','R3','R4'),key=lambda n:info[n]['rmse'])
    best_g=min(('R1','R5','R6'),key=lambda n:info[n]['rmse'])
    evidence={'seed':stamp['seed'],'input_rmse':((y-xtrue).square().mean().sqrt()).item(),
        'best_measured_qggmrf':best_q,'best_measured_gaussian':best_g,
        'R2_rmse_lower_than_R1':info['R2']['rmse']<info['R1']['rmse'],
        'R2_monotonicity':info['R2']['monotonicity'],'crop':coord}
    json_save(out/'D11_evidence.json',evidence)
    print('\nD10 measured results:',flush=True)
    for row in rows:
        print(f'{row["run"]}: cost={row["final_true_cost"]:.6f}, RMSE={row["rmse"]:.8f}, '
              f'time={row["seconds"]:.3f}s')
    print(f'Best measured QGGMRF: {best_q}; Gaussian MRF: {best_g}')
    print(f'Crop: x[{r}:{r+128}, {c}:{c+128}]; profile row={profile_row}.')
    print('Saved D6-D10 figures/tables and D11_evidence.json. Write your own observations.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['checks','shapes','baseline','runs','figures','all'])
    parser.add_argument('--data-dir',help='Folder containing kodim23.pgm and levin09_kernels/.')
    parser.add_argument('--output-dir',default=None)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--crop-row',type=int,default=160)
    parser.add_argument('--crop-col',type=int,default=384)
    parser.add_argument('--profile-row',type=int,default=224)
    parser.add_argument('--force',action='store_true',help='Rerun saved runs (replaces their files).')
    args=parser.parse_args()
    if args.threads<1: parser.error('--threads must be >=1')
    torch.set_num_threads(args.threads)
    root=Path(__file__).resolve().parent
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'outputs'
    out.mkdir(parents=True,exist_ok=True); (out/'runs').mkdir(exist_ok=True)
    image_path,kernel_path=locate_data(root,args.data_dir)
    xtrue=m.load_pgm(image_path); a=m.load_kernel(kernel_path)
    if tuple(xtrue.shape)!=(512,768) or tuple(a.shape)!=(19,19):
        raise ValueError('Use the assigned 512x768 image and 19x19 Levin kernel 1, without resizing.')
    stamp={'lab4.py':digest(root/'lab4.py'),'lab3.py':digest(lab3.__file__),
        'kodim23.pgm':digest(image_path),'levin09_kernel1.txt':digest(kernel_path),
        'seed':args.seed,'torch':str(torch.__version__),'threads':args.threads,
        'sigma_w':SIGMA_W,'p':P,'q':Q,'iterations':NITERS,'omega':OMEGA,'device':'cpu'}
    environment={'python':platform.python_version(),'pytorch':str(torch.__version__),
        'numpy':np.__version__,'matplotlib':matplotlib.__version__,'platform':platform.platform(),
        'device':'cpu','threads':args.threads,'seed':args.seed,'data_paths':[str(image_path),str(kernel_path)],
        'fingerprint':stamp,'T100_label':'Gaussian MRF as named by the lab; same finite-T QGGMRF formula.'}
    check_path=out/'checks.json'
    if args.stage in ('checks','all'):
        print('Checking gradients, zero differences, masks, and surrogate curvature...',flush=True)
        metrics=run_checks(a)
        json_save(check_path,{'fingerprint':stamp,'metrics':metrics})
        text='\n'.join(f'{k}: {v}' for k,v in metrics.items())+'\nALL CHECKS PASSED\n'
        (out/'checks.txt').write_text(text)
        print(text,flush=True)
    else:
        if not check_path.exists():
            raise RuntimeError('Run python run_lab4.py --stage checks first.')
        if json.loads(check_path.read_text()).get('fingerprint')!=stamp:
            raise RuntimeError('Code/data/settings changed. Rerun --stage checks; use a new output '
                               'directory or --force for old reconstruction caches.')
    json_save(out/'environment.json',environment)
    if args.stage in ('shapes','all'): shape_plots(out)
    if args.stage in ('baseline','runs','figures','all'):
        gen=torch.Generator().manual_seed(args.seed)
        with torch.no_grad():
            y=m.forward(xtrue,a)+SIGMA_W*torch.randn(xtrue.shape,dtype=torch.float64,generator=gen)
        if args.stage in ('baseline','runs','all'):
            torch.save({'x_true':xtrue,'y':y,'a':a,'seed':args.seed},out/'input.pt')
            run_one('R2',xtrue,y,a,out,stamp,args.force)
        if args.stage in ('runs','all'):
            for name in ('R1','R3','R4','R5','R6'):
                run_one(name,xtrue,y,a,out,stamp,args.force)
        if args.stage in ('figures','all'):
            result_figures(xtrue,y,out,stamp,args.crop_row,args.crop_col,args.profile_row)
    print('Done. Outputs:',out,flush=True)


if __name__=='__main__':
    main()
