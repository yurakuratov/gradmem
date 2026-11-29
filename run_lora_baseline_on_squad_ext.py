"""Supervised LoRA baseline on squad_ext: plain Llama-3.2-1B-Instruct, flat QA pairs.

Based on run_gpt2_on_squad.py (same Trainer, offset-based label masking, and
token-accuracy metrics). Unlike the grouped GradMem runner, each training
example is a single (passage, question, answer) row and a batch mixes rows
from different passages freely. Eval follows the squad_ext split protocol:
separate "unseen_passages" (validation) and "heldout_questions" (question_holdout) eval datasets,
so eval_unseen_passages_token_accuracy is comparable to the GradMem runs. Both
squad_ext runners also report greedy-generation ROUGE-L F1 (report-only,
enabled when rouge_max_new_tokens > 0).
"""
import json
import logging
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import accelerate
import datasets
import numpy as np
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback,
    HfArgumentParser, TrainingArguments,
)
from transformers.trainer_utils import EvalPrediction

from run_gpt2_on_squad import (
    CustomTrainer, StopOnMetricValue, collate_fn,
    compute_metrics_fn, preprocess_logits_for_metrics,
)
from squad_ext import build_left_padded_prefix, row_rouge_f1

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

logger = logging.getLogger(__name__)


@dataclass
class ExperimentArgs:
    add_eos: bool = field(default=True, kw_only=True, metadata={"help": "Append and supervise answer EOS tokens."})
    exp_path: str = field()
    per_device_batch_size: int = field()
    data_path: str = field(default="./data/squad_ext")
    pretrained_model: Optional[str] = field(default="unsloth/Llama-3.2-1B-Instruct")
    tokenizer_path: Optional[str] = field(default=None)
    # LoRA adapters on every linear block of the backbone (lm_head excluded).
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.0)
    lora_target_modules: Optional[str] = field(default=None)  # None -> "all-linear"
    gradient_accumulation_steps: Optional[int] = field(default=1)
    total_batch_size: Optional[int] = field(default=None)
    metric_for_best_model: Optional[str] = field(default="unseen_passages_token_accuracy")
    warmup_steps: Optional[int] = field(default=1000)
    max_steps: Optional[int] = field(default=50000)
    logging_steps: Optional[int] = field(default=500)
    eval_steps: Optional[int] = field(default=500)
    per_device_eval_batch_size: Optional[int] = field(default=None)
    weight_decay: Optional[float] = field(default=0.0)
    learning_rate: Optional[float] = field(default=1e-04)
    adam_beta1: Optional[float] = field(default=0.9)
    adam_beta2: Optional[float] = field(default=0.999)
    adam_epsilon: Optional[float] = field(default=1e-8)
    lr_scheduler_type: Optional[str] = field(default="constant_with_warmup")
    early_stopping_patience: Optional[int] = field(default=500)
    seed: Optional[int] = field(default=142)
    resume_from_checkpoint: Optional[str] = field(default=None)
    dataloader_num_workers: int = field(default=4)
    # Evaluation-only: greedy generation length for ROUGE-L F1. Report-only;
    # checkpoint selection still uses metric_for_best_model. 0 disables
    # generation entirely (teacher-forced metrics only).
    rouge_max_new_tokens: int = field(default=32)


def validate_args(args):
    if args.lora_r <= 0:
        raise ValueError("lora_r must be positive")
    if args.pretrained_model is None:
        raise ValueError("The baseline trains a pretrained instruct model; set --pretrained_model")
    if not args.metric_for_best_model.startswith(("unseen_passages_", "heldout_questions_")):
        raise ValueError(
            "metric_for_best_model must select one of the squad_ext eval splits "
            "(unseen_passages_* or heldout_questions_*); eval datasets are a dict")
    if args.rouge_max_new_tokens < 0:
        raise ValueError("rouge_max_new_tokens must be nonnegative (0 disables generation ROUGE-L)")


def flatten_qa_pairs(passages):
    """One flat row per (passage, question); matches PassageQACollator's format."""
    rows = {"context": [], "query": [], "target": [], "qa_id": []}
    for passage in passages:
        if not passage["qas"]:
            raise ValueError(f"Passage {passage['id']} has an empty QA pool")
        for qa in passage["qas"]:
            answer = qa["answers"]["text"][0].strip()
            if not answer:
                raise ValueError(f"Empty target: {qa['id']}")
            rows["context"].append(passage["context"])
            rows["query"].append(f"Question: {qa['question'].strip()}\nAnswer: ")
            rows["target"].append(answer)
            rows["qa_id"].append(qa["id"])
    return datasets.Dataset.from_dict(rows)


def preprocess_logits_for_metrics_with_rouge(logits, labels):
    """Argmax the teacher-forced logits; pass generation ROUGE scores through.

    prediction_step returns (raw_logits, rouge[B, 1]); evaluation_loop applies
    this before gathering, so the tuple has to be unwrapped here.
    """
    if isinstance(logits, tuple):
        teacher_forced, rouge_scores = logits
        return preprocess_logits_for_metrics(teacher_forced, labels), rouge_scores
    return preprocess_logits_for_metrics(logits, labels)


def rouge_augmented_compute_metrics(eval_pred, ignore_token_ids, tokenizer):
    """Existing teacher-forced metrics plus mean generation ROUGE-L F1."""
    predictions = eval_pred.predictions
    rouge_scores = None
    if isinstance(predictions, tuple):
        predictions, rouge_scores = predictions
        eval_pred = EvalPrediction(
            predictions=predictions, label_ids=eval_pred.label_ids, inputs=eval_pred.inputs)
    metrics = compute_metrics_fn(eval_pred, ignore_token_ids, tokenizer)
    if rouge_scores is not None:
        scores = np.asarray(rouge_scores, dtype=np.float64).reshape(-1)
        metrics["rouge_l_f1"] = float(scores.sum() / max(scores.size, 1))
    return metrics


class RougeGenerationTrainer(CustomTrainer):
    """Adds per-batch greedy-generation ROUGE counts to the shared eval loop.

    Returns (loss, (teacher_forced_logits, rouge[B, 1]), labels); the tuple is
    unwrapped by preprocess_logits_for_metrics_with_rouge and
    rouge_augmented_compute_metrics.
    """

    def __init__(self, *args, rouge_max_new_tokens=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.rouge_max_new_tokens = rouge_max_new_tokens

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        loss, logits, labels = super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys)
        if prediction_loss_only or logits is None:
            return loss, logits, labels
        if self.rouge_max_new_tokens == 0:
            # ROUGE disabled: return the plain teacher-forced output so the
            # preprocess/metrics wrappers take their no-ROUGE path.
            return loss, logits, labels
        tokenizer = self.processing_class
        prefix, prefix_mask = build_left_padded_prefix(
            inputs["input_ids"], inputs["labels"], tokenizer.pad_token_id)
        generate_model = self.accelerator.unwrap_model(model)
        with torch.no_grad():
            sequences = generate_model.generate(
                input_ids=prefix,
                attention_mask=prefix_mask,
                max_new_tokens=self.rouge_max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = sequences[:, prefix.size(1):]
        rouge = row_rouge_f1(
            generated, inputs["labels"], tokenizer, tokenizer.pad_token_id)
        rouge = rouge.to(device=logits.device, dtype=torch.float64).unsqueeze(1)
        return loss, (logits, rouge), labels


def main():
    args = HfArgumentParser(ExperimentArgs).parse_args_into_dataclasses()[0]
    validate_args(args)
    accel = accelerate.Accelerator()
    if accel.num_processes not in (1, 2):
        raise ValueError("This runner supports NP=1 (validated) or NP=2 (DDP); other process counts are not wired")
    transformers.set_seed(args.seed)
    from accelerate.logging import get_logger
    logger = get_logger(__name__)
    transformers.utils.logging.set_verbosity(logging.INFO)

    logger.info("num processes: %s", accel.num_processes)
    logger.info("mixed precision: %s", accel.mixed_precision)
    logger.info("accelerator state: %s", accel.state)

    dataset = datasets.load_from_disk(args.data_path)
    if not all(name in dataset and len(dataset[name]) for name in ("train", "validation", "question_holdout")):
        raise ValueError("Expected nonempty train, validation, and question_holdout passage splits")
    flat_train = flatten_qa_pairs(dataset["train"])
    flat_eval = {
        "unseen_passages": flatten_qa_pairs(dataset["validation"]),
        "heldout_questions": flatten_qa_pairs(dataset["question_holdout"]),
    }
    logger.info(
        "flat QA rows: train=%d unseen_passages=%d heldout_questions=%d",
        len(flat_train), len(flat_eval["unseen_passages"]), len(flat_eval["heldout_questions"]),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    output = Path(args.exp_path)
    if accel.is_main_process:
        if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
            raise FileExistsError(f"Refusing to overwrite nonempty experiment directory: {output}")
        output.mkdir(parents=True, exist_ok=True)
    accel.wait_for_everyone()

    manifest_path = Path(args.data_path) / "split_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        print("WARNING: split_manifest.json missing from data_path; dataset provenance not recorded", flush=True)
        manifest = {"missing": "split_manifest.json"}

    total_batch = args.per_device_batch_size * accel.num_processes * args.gradient_accumulation_steps
    if args.total_batch_size is not None and args.total_batch_size != total_batch:
        raise ValueError("total_batch_size must equal rows/device * processes * accumulation")
    args.total_batch_size = total_batch
    if accel.is_main_process:
        with (output / "config.json").open("w") as stream:
            json.dump({
                "cli_args": vars(args), "dataset_manifest": manifest,
                "loss_reduction": "Trainer token-mean CE over answer tokens only",
                "batch_unit": "flat QA pairs (passages may mix within a batch)",
                "metrics": (
                    "teacher-forced answer-token accuracy, per-question exact token match"
                    + (
                        f", generation ROUGE-L F1 (greedy, max_new_tokens={args.rouge_max_new_tokens}, "
                        "report-only; checkpoint selection uses metric_for_best_model)"
                        if args.rouge_max_new_tokens > 0 else ""
                    )
                ),
                "mixed_precision": accel.mixed_precision,
                "accelerator_state": str(accel.state),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "versions": {
                    "torch": torch.__version__, "transformers": transformers.__version__,
                    "datasets": datasets.__version__, "accelerate": accelerate.__version__,
                },
            }, stream, indent=2)

    model = AutoModelForCausalLM.from_pretrained(args.pretrained_model)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=args.lora_target_modules or "all-linear",
    )
    model = get_peft_model(model, peft_config)
    if accel.is_main_process:
        model.print_trainable_parameters()
    logger.info("model config: %s", model.config)

    def data_collator(batch):
        return collate_fn(batch, tokenizer, add_eos=args.add_eos)

    ignore_token_ids = []

    def compute_metrics(eval_pred):
        return rouge_augmented_compute_metrics(eval_pred, ignore_token_ids, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(output), logging_dir=str(output), max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size or args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps, weight_decay=args.weight_decay,
        learning_rate=args.learning_rate, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon, lr_scheduler_type=args.lr_scheduler_type,
        bf16=accel.mixed_precision == "bf16", fp16=accel.mixed_precision == "fp16",
        eval_strategy="steps", save_strategy="steps", save_steps=args.eval_steps,
        eval_steps=args.eval_steps, logging_steps=args.logging_steps,
        report_to="tensorboard", metric_for_best_model=args.metric_for_best_model,
        load_best_model_at_end=True, greater_is_better=True, eval_on_start=True,
        remove_unused_columns=False, include_for_metrics=["inputs"],
        include_num_input_tokens_seen=True, save_total_limit=1,
        dataloader_num_workers=args.dataloader_num_workers, dataloader_pin_memory=True,
        seed=args.seed, label_names=["labels"],
    )

    trainer = RougeGenerationTrainer(
        model=model, args=training_args, train_dataset=flat_train,
        eval_dataset=flat_eval, data_collator=data_collator,
        compute_metrics=compute_metrics, processing_class=tokenizer,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics_with_rouge,
        rouge_max_new_tokens=args.rouge_max_new_tokens,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience),
                   StopOnMetricValue(metric_name="unseen_passages_exact_match", value=1.0),
                   ],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    logger.info("training done. running final evaluation...")
    metrics = trainer.evaluate()
    logger.info("%s", metrics)
    trainer.save_metrics(split="all", metrics=metrics)
    trainer.state.save_to_json(output / "trainer_state.json")


if __name__ == "__main__":
    main()
