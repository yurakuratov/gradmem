"""Short, read-only SR004 environment/data and BF16 GPU access probe."""
import json
from pathlib import Path
import socket
import subprocess
import sys

print('SR004_HOST',socket.gethostname(),'PYTHON',sys.executable,sys.version,flush=True)
paths=['/home/jovyan/kairov','/home/jovyan/kairov/envs/wam-ttt-v2/bin/python',
       '/home/jovyan/kairov/data/gradmem/data/d2l_gemma_fw250k_c256_q4_seed143_stream_v1',
       '/home/jovyan/kairov/data/.cache/huggingface','/home/jovyan/kairov/data/jobs']
for name in paths:
    path=Path(name)
    print('PATH_CHECK',name,path.exists(),str(path.resolve()),flush=True)
manifest=Path(paths[2])/'split_manifest.json'
if manifest.exists():
    print('DATASET_SPLITS',json.loads(manifest.read_text()).get('splits'),flush=True)
env_code="import sys,torch,datasets,transformers,accelerate;print('PROJECT_ENV',sys.executable,torch.__version__,datasets.__version__,transformers.__version__,accelerate.__version__,flush=True)"
if Path(paths[1]).exists():
    subprocess.run([paths[1],'-c',env_code],check=False)
subprocess.run(['nvidia-smi'],check=True)
gpu_code="import torch;print('TORCH',torch.__version__,'CUDA',torch.version.cuda,'DEVICES',torch.cuda.device_count(),flush=True);assert torch.cuda.is_available();x=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16);y=x@x;torch.cuda.synchronize();assert torch.isfinite(y).all();print('BF16_GPU_MATMUL_OK',torch.cuda.get_device_name(0),flush=True)"
try:
    subprocess.run([sys.executable,'-c',gpu_code],check=True)
finally:
    subprocess.run(['nvidia-smi'],check=False)
print('SR004_ACCESS_GPU_PROBE_OK',flush=True)
