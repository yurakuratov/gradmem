"""Four-rank generation benchmark smoke test using a few real validation rows."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from accelerate import Accelerator
from datasets import DatasetDict, load_from_disk
from analysis_tools.benchmark_generation_eval import evaluate_checkpoint

accelerator = Accelerator()
root = Path(os.environ['CLOUDRU_JOB_DIR'])/'benchmark_smoke_data'
if accelerator.is_main_process:
    for name in ('squad','drop','ropes'):
        original=load_from_disk(str(Path(os.environ['JOBS_DATA_DIR'])/name))['validation']
        DatasetDict({'validation':original.select(range(8))}).save_to_disk(str(root/name))
accelerator.wait_for_everyone()
evaluate_checkpoint(os.environ['RESUME_FROM_CHECKPOINT'],root,
    Path(os.environ['CLOUDRU_JOB_DIR'])/'benchmark_smoke_results',batch_size=2,max_new_tokens=8)
print('GENERATION_BENCHMARK_SMOKE_OK',accelerator.process_index,flush=True)
