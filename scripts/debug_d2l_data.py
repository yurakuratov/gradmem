"""Read-only inspection of shared D2L data and the training environment."""
import json
import os
from pathlib import Path
import subprocess
import torch
import pyarrow.parquet as pq

subprocess.run(['nvidia-smi'], check=True)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), flush=True)
root = Path(os.environ['JOBS_DATA_DIR'])
print('DATA ROOT', root, flush=True)
for path in sorted(root.iterdir()):
    print('DATA ENTRY', path.name, flush=True)
files = list(root.rglob('*gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0/**/*.parquet'))
if not files:
    files = [p for p in root.rglob('*.parquet') if 'd2l' in str(p).lower()]
print('D2L PARQUET COUNT', len(files), flush=True)
if not files:
    raise SystemExit('No D2L parquet files located under JOBS_DATA_DIR')
for path in sorted(files)[:8]:
    print('FILE', path, flush=True)
path = next((p for p in sorted(files) if 'fw_qa' in str(p)), sorted(files)[0])
parquet = pq.ParquetFile(path)
print('SCHEMA', parquet.schema_arrow, 'ROWS', parquet.metadata.num_rows, flush=True)
row = next(parquet.iter_batches(batch_size=1)).to_pylist()[0]
print('ROW SHAPES', {k: len(v) if isinstance(v, list) else type(v).__name__ for k,v in row.items()}, flush=True)
print('CONTEXT HEAD', row['ctx_ids'][:12], flush=True)
print('FIRST QUERY LEN', len(row['input_ids'][0]), 'BOUNDARY', row['response_start_end'][0], flush=True)
print('FIRST LOGPROBS SHAPE', len(row['logprobs_vals'][0]), len(row['logprobs_vals'][0][0]), flush=True)
print('DEBUG_DATA_OK', flush=True)
