"""Standalone full-set generation benchmark evaluation of a GradMem checkpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from accelerate import Accelerator
from transformers import AutoTokenizer
from grad_memgpt import GradMemGPT
from benchmark_eval import GenerationBenchmarkEvaluator


def evaluate_checkpoint(checkpoint, data_root, output_dir, batch_size=4, max_new_tokens=256):
    accelerator = Accelerator()
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side='right')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    evaluator = GenerationBenchmarkEvaluator(data_root, interval=1,
        batch_size=batch_size, max_new_tokens=max_new_tokens)
    model = GradMemGPT.from_pretrained(checkpoint).to(accelerator.device)
    state_file = Path(checkpoint)/'trainer_state.json'
    step = json.loads(state_file.read_text())['global_step'] if state_file.exists() else 0
    trainer = SimpleNamespace(accelerator=accelerator, model_wrapped=model,
        processing_class=tokenizer, state=SimpleNamespace(global_step=step),
        args=SimpleNamespace(output_dir=str(output)))
    result = evaluator.run(trainer)
    accelerator.wait_for_everyone()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--max-new-tokens',type=int,default=256)
    args=parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.data_root, args.output_dir,
        args.batch_size, args.max_new_tokens)


if __name__=='__main__':main()
