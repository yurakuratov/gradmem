"""Build a reviewable SR006 debug job with source embedded (no remote S3 copy).

The job runs one GPU within the instance type from job.yaml. Commands, original
launcher, and source hashes are recorded in the unique shared debug directory.
This only generates YAML; submit it explicitly with cloudru jobs submit.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import uuid
import zlib
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('job_d2l_smoke.yaml'))
    p.add_argument('--command', default='python scripts/smoke_d2l_training.py')
    p.add_argument('--description', default='egm-d2l-ce-kl-gpu-smoke')
    p.add_argument('--gpu-count', type=int, choices=(1,2,4), default=1)
    p.add_argument('--region', default='SR006', choices=('SR006','SR004'))
    p.add_argument('--python', default='/home/jovyan/kairov/envs/wam-ttt-v2/bin/python')
    p.add_argument('--payload-kind', choices=('debug','training','resume'), default='debug')
    args = p.parse_args()
    files = ['scripts/fetch_d2l_prepared.py', 'oom_retry.py', 'scripts/smoke_oom_retry.py', 'scripts/run_d2l_pairs_sr004_50k.sh', 'scripts/run_d2l_pairs_full.sh', 'prepare_d2l_pairs.py', 'benchmark_eval.py', 'analysis_tools/benchmark_generation_eval.py', 'scripts/smoke_benchmark_eval.py', 'grad_memgpt.py', 'run_gradmemgpt_on_squad.py', 'run_gradmemgpt_on_squad_ext.py',
             'squad_utils.py', 'squad_ext.py', 'd2l_data.py', 'prepare_d2l.py', 'prepare_d2l_streaming.py', 'augment_squad.py',
             'scripts/run_d2l_sr004_all.sh', 'scripts/probe_d2l_2gpu.sh', 'scripts/run_d2l_rank8_full.sh', 'scripts/smoke_d2l_training.py', 'scripts/inspect_d2l_debug_results.py', 'scripts/debug_d2l_pipeline.sh', 'scripts/run_gradmemgpt_on_squad_ext.sh',
             'scripts/run_energygradmem_on_d2l.sh', 'accelerate.yaml', 'accelerate_multi_gpu.yaml', 'tests/test_d2l_data.py',
             'templates/d2l_gemma_2_2b_it.jinja', 'templates/LICENSE.d2l', 'analysis_tools/squad_generation_eval.py']
    if args.payload_kind in ('training','resume'):
        omitted = {'tests/test_d2l_data.py', 'scripts/smoke_benchmark_eval.py',
                   'analysis_tools/benchmark_generation_eval.py', 'scripts/inspect_d2l_debug_results.py',
                   'scripts/debug_d2l_pipeline.sh', 'scripts/run_d2l_sr004_all.sh'}
        if args.payload_kind == 'resume':
            omitted.update({'prepare_d2l_streaming.py', 'prepare_d2l_pairs.py', 'prepare_d2l.py',
                            'scripts/smoke_d2l_training.py', 'analysis_tools/squad_generation_eval.py', 'augment_squad.py'})
        files = [name for name in files if name not in omitted]
    # Eager attention uses no optional attention-kernel package. Keeping this
    # payload below the host's single-argument limit avoids bootstrap failure.
    source = {p: Path(p).read_text() for p in files}
    payload = base64.b64encode(zlib.compress(json.dumps(source).encode(), 9)).decode()
    run_name = 'egm-d2l-debug-' + uuid.uuid4().hex[:8]
    manifest = {'command': args.command, 'payload_kind':args.payload_kind, 'source_sha256': {
        k: hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()}}
    code = f'''import base64,zlib,json,os,subprocess
from pathlib import Path
root=Path(os.environ['CLOUDRU_JOBS_ROOT'])/{run_name!r}
root.parent.mkdir(parents=True,exist_ok=True)
root.mkdir()
Path(os.environ['JOBS_RUNS_DIR']).mkdir(parents=True,exist_ok=True)
files=json.loads(zlib.decompress(base64.b64decode({payload!r})))
for name,content in files.items():
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
(root/'source_manifest.json').write_text({json.dumps(manifest,indent=2)!r})
(root/'data').symlink_to(os.environ['JOBS_DATA_DIR'])
(root/'runs').symlink_to(os.environ['JOBS_RUNS_DIR'])
os.chdir(root)
os.environ['PATH']={str(Path(args.python).parent)!r}+':'+os.environ.get('PATH','')
os.environ['CUDA_VISIBLE_DEVICES']={','.join(str(i) for i in range(args.gpu_count))!r}
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CLOUDRU_JOB_DIR']=str(root)
print('DEBUG_SOURCE_DIR',root,flush=True)
try:
 subprocess.run(['/bin/bash','-c',{args.command!r}],check=True)
finally:
 subprocess.run(['nvidia-smi'],check=False)
'''
    outer = base64.b64encode(zlib.compress(code.encode(), 9)).decode()
    config = yaml.safe_load(Path('job.yaml').read_text())
    job = config['job']
    # Python and child commands use the original job environment explicitly.
    python = args.python
    job['env_variables']['PATH'] = str(Path(python).parent) + ':/usr/local/bin:/usr/bin:/bin'
    job['job_desc'] = args.description
    job['region'] = args.region
    if args.region == 'SR004':
        job['instance_type'] = f'a100.{args.gpu_count}gpu'
    else:
        job['instance_type'] = f'a100plus.{args.gpu_count}gpu.80vG.{12*args.gpu_count}C.{96*args.gpu_count}G'
    job['env_variables']['CUDA_HOME'] = str(Path(python).parent.parent)
    for name in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE'):
        job['env_variables'][name] = job['env_variables']['HF_HOME'] + '/hub'
    job['script'] = shlex.quote(python) + ' -c ' + shlex.quote(
        'import base64,zlib;exec(zlib.decompress(base64.b64decode(' + repr(outer) + ')))')
    if len(job['script'].encode()) >= 120000:
        raise ValueError('Embedded debug script exceeds the safe command size')
    args.output.write_text(yaml.safe_dump({'job': job}, sort_keys=False))
    print('Generated', args.output, 'source directory', run_name, 'command', args.command)


if __name__ == '__main__':
    main()
