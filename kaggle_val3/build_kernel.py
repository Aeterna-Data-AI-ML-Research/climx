"""Write a private native LOSO kernel that runs src/run_pipeline.py --mode validate for a list of argument sets.

    python kaggle_val3/build_kernel.py <slug-suffix> '<json list of {"target":..,"args":[..]}>'
    kaggle kernels push -p kaggle_val3/<slug-suffix>
"""
import base64, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name, runs = sys.argv[1], json.loads(sys.argv[2])
SRCS = ['src/climx_core.py', 'src/emulator.py', 'src/fullres.py', 'src/lite_data.py', 'src/run_pipeline.py', 'ref/rnNSE.py']
FILES = {k: base64.b64encode(open(f'{ROOT}/{k}', 'rb').read()).decode() for k in SRCS}
body = f'''# ClimX native leave-one-scenario-out validation ({name}); private, no submission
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
lite = os.path.dirname(glob.glob('/kaggle/input/**/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_forcings_all.nc', recursive=True)[0])
t0 = time.time()
for run in {json.dumps(runs)}:
    cmd = [sys.executable, f'{{ROOT}}/src/run_pipeline.py', '--data', '/nonexistent', '--lite', lite, '--cache', '/tmp/cache',
           '--grid', 'full', '--mode', 'validate', '--target', run['target']] + [str(a) for a in run['args']]
    r = subprocess.run(cmd)
    print('run', run, 'rc', r.returncode, 'elapsed', round(time.time() - t0), 's', 'peakRSS GB',
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, flush=True)
    if os.path.exists('/tmp/cache/results.jsonl'): shutil.copy('/tmp/cache/results.jsonl', '/kaggle/working/results.jsonl')
shutil.rmtree(ROOT, ignore_errors=True)
'''
os.makedirs(f'{ROOT}/kaggle_val3/{name}', exist_ok=True)
open(f'{ROOT}/kaggle_val3/{name}/climx_val3.py', 'w').write(body)
meta = json.load(open(f'{ROOT}/kaggle_val2/kernel-metadata.json'))
meta.update(id=f'moranzavdi/climx-native-3fold-{name}', title=f'climx native 3fold {name}', code_file='climx_val3.py', is_private=True)
json.dump(meta, open(f'{ROOT}/kaggle_val3/{name}/kernel-metadata.json', 'w'), indent=1)
print('wrote', f'kaggle_val3/{name}', len(runs), 'runs', meta['id'], 'private' if meta['is_private'] else 'PUBLIC')
