"""Write kaggle_diag/climx_diag.py: private diagnostic kernel (SSP3-7.0 held out, saves predicted + true indices).

    python kaggle_diag/build_kernel.py && kaggle kernels push -p kaggle_diag
"""
import base64, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRCS = ['src/climx_core.py', 'src/emulator.py', 'src/fullres.py', 'src/lite_data.py', 'src/run_pipeline.py', 'ref/rnNSE.py']
FILES = {k: base64.b64encode(open(f'{ROOT}/{k}', 'rb').read()).decode() for k in SRCS}
# (target, M, bw, pr_scale): baseline (reproduces the validation run) and precipitation delta switched off
RUNS = [['ssp370', 200, 0.5, 1.0], ['ssp370', 200, 0.5, 0.0]]
body = f'''# ClimX diagnostic (private, no submission): native LOSO SSP3-7.0, saves predicted and true indices per land cell
import os, sys, glob, base64, time, resource, shutil, subprocess, json
FILES = {json.dumps(FILES)}
ROOT = '/kaggle/working/climx'
for k, v in FILES.items():
    os.makedirs(os.path.dirname(f'{{ROOT}}/{{k}}'), exist_ok=True)
    open(f'{{ROOT}}/{{k}}', 'wb').write(base64.b64decode(v))
os.makedirs('/tmp/cache', exist_ok=True)
for p in glob.glob('/kaggle/input/**/*_mm.npz', recursive=True) + glob.glob('/kaggle/input/**/*_tas*.npy', recursive=True) + glob.glob('/kaggle/input/**/*_pr.npy', recursive=True):
    dst = '/tmp/cache/' + os.path.basename(p)
    if not os.path.exists(dst): os.symlink(p, dst)
print(sorted(os.listdir('/tmp/cache')), flush=True)
lite = os.path.dirname(glob.glob('/kaggle/input/**/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_forcings_all.nc', recursive=True)[0])
t0 = time.time()
for tgt, M, bw, prs in {json.dumps(RUNS)}:
    out = f'/kaggle/working/diag_{{tgt}}_M{{M}}_bw{{bw}}_pr{{prs}}.npz'
    cmd = [sys.executable, f'{{ROOT}}/src/run_pipeline.py', '--data', '/nonexistent', '--lite', lite, '--cache', '/tmp/cache',
           '--grid', 'full', '--mode', 'validate', '--target', tgt, '--M', str(M), '--bw', str(bw), '--pr_scale', str(prs), '--save', out]
    r = subprocess.run(cmd)
    print('run', tgt, M, bw, prs, 'rc', r.returncode, 'elapsed', round(time.time()-t0), 's', 'peakRSS GB', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1e6, flush=True)
    if os.path.exists('/tmp/cache/results.jsonl'): shutil.copy('/tmp/cache/results.jsonl', '/kaggle/working/results.jsonl')
shutil.rmtree(ROOT, ignore_errors=True)
'''
open(f'{ROOT}/kaggle_diag/climx_diag.py', 'w').write(body)
print('wrote kaggle_diag/climx_diag.py', len(body), 'chars')
