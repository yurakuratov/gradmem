"""Train GradMem with one WRITE trajectory and all selected READs per passage."""
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
from typing import Optional

import accelerate
import datasets
import numpy as np
from safetensors.torch import load_file
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, EarlyStoppingCallback, HfArgumentParser, TrainingArguments

from grad_memgpt import GradMemGPT, GradMemGPTConfig
from run_gradmemgpt_on_squad import CustomTrainer, ExperimentArgs as SquadExperimentArgs
from squad_utils import answer_end_token_id
from squad_ext import (
    PassageQACollator, build_left_padded_prefix, compute_grouped_metrics,
    limit_training_questions, passage_metric_counts, passage_rouge_f1_counts,
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentArgs(SquadExperimentArgs):
    dataset_format: str = field(default="squad")
    pack_context_tokens: int = field(default=0)
    pack_max_queries: int = field(default=24)
    pack_mix_d2l: bool = field(default=False)
    outer_objective: str = field(default="ce")
    fail_on_nonfinite: bool = field(default=False)
    oom_retry: bool = field(default=False)
    oom_fallback_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Deprecated and ignored: OOM retry halving starts from the full batch size."},
    )
    gen_lora_l1_reg_coef: float = field(default=0.0)
    # Inherit every argument from the regular SQuAD runner.
    data_path: str = field(default="./data/squad_ext")
    dataset_name: str = field(default="squad_ext")
    tokenizer_path: str = field(default="unsloth/Llama-3.2-1B-Instruct")
    pretrained_model: Optional[str] = field(default="unsloth/Llama-3.2-1B-Instruct")
    metric_for_best_model: Optional[str] = field(default="unseen_passages_token_accuracy")
    memory_backend: Optional[str] = field(default="lora")
    grad_mode: Optional[str] = field(default="second")
    use_adam: Optional[bool] = field(default=False)
    use_write_lora: bool = field(default=True)
    write_lora_r: int = field(default=8)
    write_lora_alpha: int = field(default=16)
    write_lora_dropout: float = field(default=0.0)
    write_lora_target_modules: Optional[str] = field(default=None)
    freeze_backbone: bool = field(default=False)
    last_K_second_order: Optional[int] = field(default=None)
    per_device_eval_batch_size: Optional[int] = field(default=None)
    max_q_per_passage: int = field(
        default=0, metadata={"help": "Fixed training questions per passage at most; 0 keeps all."},
    )
    resume_from_checkpoint: Optional[str] = field(default=None)
    eval_only: bool = field(default=False)
    eval_heldout_questions: bool = field(default=True)
    generation_eval_steps: int = field(default=0, metadata={"help":"Independent generation benchmark interval; 0 disables."})
    generation_eval_data_root: str = field(default="./data")
    generation_eval_batch_size: int = field(default=4, metadata={"help":"Questions per generation READ; WRITE processes one passage at a time."})
    generation_eval_max_new_tokens: int = field(default=256)
    dataloader_num_workers: int = field(default=4)
    # Energy WRITE objectives (GradMemGPTConfig supports them; the model handles
    # the inner objective; READ outer loss stays target CE).
    write_objective: Optional[str] = field(default="reconstruction")
    write_energy_weight: float = field(default=1.0)
    write_reconstruction_weight: float = field(default=1.0)
    use_layerwise_energy: bool = field(default=False)
    energy_head_hidden_dim: Optional[int] = field(default=None)
    # Evaluation-only: greedy generation length for ROUGE-L F1. Report-only;
    # checkpoint selection still uses metric_for_best_model. 0 disables
    # generation entirely (teacher-forced metrics only).
    rouge_max_new_tokens: int = field(default=32)


def validate_args(args):
    if args.oom_retry and args.dataset_format != 'd2l_pair':
        raise ValueError("OOM retry requires flat pairs")
    if args.generation_eval_steps < 0 or args.generation_eval_batch_size < 1 or args.generation_eval_max_new_tokens < 1:
        raise ValueError("Invalid generation benchmark interval, batch size or generation token cap")
    if not math.isfinite(args.gen_lora_l1_reg_coef) or args.gen_lora_l1_reg_coef < 0:
        raise ValueError("gen_lora_l1_reg_coef must be finite and nonnegative")
    if args.gen_lora_l1_reg_coef and args.memory_backend != "lora":
        raise ValueError("Generated-LoRA L1 requires memory_backend=lora")
    if args.dataset_format not in ("squad", "d2l", "d2l_pair") or args.outer_objective not in ("ce", "kl"):
        raise ValueError("Expected dataset_format=squad|d2l|d2l_pair and outer_objective=ce|kl")
    if args.outer_objective == "kl" and args.dataset_format not in ("d2l", "d2l_pair"):
        raise ValueError("KL requires released D2L targets")
    if args.dataset_format == "d2l_pair" and args.max_q_per_passage:
        raise ValueError("Flat pair mode uses every prepared QA; max_q_per_passage must be 0")
    if args.dataset_format == "d2l_pair" and args.eval_heldout_questions:
        raise ValueError("Flat pair mode has no held-out-question pool; disable eval_heldout_questions")
    if args.outer_objective == "kl" and args.read_focal_gamma != 0:
        raise ValueError("KL requires read_focal_gamma=0")
    # The launcher uses PRETRAINED_MODEL=None to request a scratch model.
    if args.pretrained_model in ("", "None"):
        args.pretrained_model = None
    if args.memory_backend not in ("prefix", "lora", "kv_cache"):
        raise ValueError("memory_backend must be prefix, lora, or kv_cache")
    if args.use_gradient_checkpointing:
        raise ValueError(
            "Grouped READ requires use_gradient_checkpointing=false: the existing "
            "stateful memory/WRITE-adapter hooks are not preserved on checkpoint recomputation."
        )
    if args.use_adam and args.grad_mode == "second":
        raise ValueError("Use SGD (use_adam=false) for differentiable second-order WRITE")
    if args.use_write_lora and (args.grad_mode != "second" or args.last_K_second_order == 0):
        raise ValueError("WRITE LoRA needs second-order WRITE steps to receive the READ meta-gradient")
    if args.memory_backend != "prefix" and args.n_ctrl_tokens != 0:
        raise ValueError("LoRA/KV memory does not use prefix control tokens; set n_ctrl_tokens=0")
    if args.pretrained_model is not None and args.base_model is not None:
        raise ValueError("Set either pretrained_model or base_model, not both")
    if args.per_device_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and accumulation must be positive")
    if args.max_q_per_passage < 0:
        raise ValueError("max_q_per_passage must be nonnegative (0 keeps all training questions)")
    if args.eval_only and not (args.init_checkpoint or args.resume_from_checkpoint):
        raise ValueError("eval_only requires init_checkpoint or resume_from_checkpoint")
    if args.rouge_max_new_tokens < 0:
        raise ValueError("rouge_max_new_tokens must be nonnegative (0 disables generation ROUGE-L)")


def build_model(args, tokenizer):
    config = None
    if args.pretrained_model is None:
        names = {"gpt2": "gpt2", "pythia": "EleutherAI/pythia-160m",
                 "llama": "unsloth/Llama-3.2-1B-Instruct"}
        if args.base_model not in names:
            raise ValueError(f"Unsupported scratch base_model: {args.base_model}")
        config = AutoConfig.from_pretrained(names[args.base_model])
        if args.base_model == "gpt2":
            config.n_layer, config.n_head, config.n_embd = args.n_layer, args.n_head, args.n_embd
        else:
            config.num_hidden_layers = args.n_layer
            config.num_attention_heads = args.n_head
            config.hidden_size = args.n_embd
            config.intermediate_size = args.n_embd * 4
            if args.base_model == "llama":
                config.num_key_value_heads = args.n_head
                config.head_dim = args.n_embd // args.n_head
        config.vocab_size = len(tokenizer)
        config.pad_token_id, config.bos_token_id, config.eos_token_id = (
            tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)
        config.use_cache = False
    model_config = GradMemGPTConfig(
        pretrained_model=args.pretrained_model, base_config=config,
        memory_backend=args.memory_backend, n_mem_tokens=args.n_mem_tokens, K=args.K,
        K_sampling=args.K_sampling, K_min=args.K_min, K_max=args.K_max,
        ilr_min=args.ilr_min, ilr_max=args.ilr_max, ilr_sample_unique=args.ilr_sample_unique,
        ilr_warmup_steps=args.ilr_warmup_steps,
        lr=args.inner_lr, use_adam=args.use_adam, grad_mode=args.grad_mode,
        last_K_second_order=args.last_K_second_order, n_ctrl_tokens=args.n_ctrl_tokens,
        inner_clip_value=args.inner_clip_value, inner_clip_norm=args.inner_clip_norm,
        memory_noise_sigma=args.memory_noise_sigma, use_mem_proj=args.use_mem_proj,
        mem_proj_mode=args.mem_proj_mode, use_write_head=args.use_write_head,
        use_write_lora=args.use_write_lora, write_lora_r=args.write_lora_r,
        write_lora_alpha=args.write_lora_alpha, write_lora_dropout=args.write_lora_dropout,
        write_lora_target_modules=args.write_lora_target_modules,
        lora_mem_placement=args.lora_mem_placement, lora_mem_r=args.lora_mem_r,
        lora_mem_proj_r=int(args.lora_mem_proj_r or 0),
        lora_mem_proj_mode=args.lora_mem_proj_mode or "linear",
        lora_mem_alpha=args.lora_mem_alpha, lora_mem_dropout=args.lora_mem_dropout,
        lora_mem_layers=args.lora_mem_layers, lora_mem_target_modules=args.lora_mem_target_modules,
        kv_mem_layers=args.kv_mem_layers, freeze_backbone=args.freeze_backbone,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_inner_loop_checkpointing=bool(args.use_inner_loop_checkpointing),
        attn_implementation=args.attn_implementation, read_focal_gamma=args.read_focal_gamma,
        use_fused_ops=bool(args.use_fused_ops),
        write_objective=args.write_objective,
        write_energy_weight=args.write_energy_weight,
        write_reconstruction_weight=args.write_reconstruction_weight,
        use_layerwise_energy=args.use_layerwise_energy,
        energy_head_hidden_dim=args.energy_head_hidden_dim,
    )
    model = GradMemGPT(model_config)
    # Trainer otherwise aligns the wrapper's config with the tokenizer later.
    # Keep the READ backbone consistent too (generation uses its EOS ID).
    for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
        token_id = getattr(tokenizer, name)
        if token_id is not None:
            setattr(model.config, name, token_id)
            setattr(model.read_model.config, name, token_id)
            if model.generation_config is not None:
                setattr(model.generation_config, name, token_id)
            if model.read_model.generation_config is not None:
                setattr(model.read_model.generation_config, name, token_id)
    if args.init_checkpoint and args.init_base_checkpoint:
        raise ValueError("Specify only one initialization checkpoint")
    if args.init_checkpoint or args.init_base_checkpoint:
        # GradMemGPT's root loader remaps plain backbone keys through PEFT's
        # base_model.model/base_layer wrappers. Loading directly into PeftModel
        # with strict=False would silently leave those base weights unloaded.
        ckpt_path = Path(args.init_checkpoint or args.init_base_checkpoint)
        if ckpt_path.is_dir():
            index_file = ckpt_path / "model.safetensors.index.json"
            single_file = ckpt_path / "model.safetensors"
            if index_file.exists():
                index = json.loads(index_file.read_text())
                state_dict = {}
                for shard in sorted(set(index["weight_map"].values())):
                    state_dict.update(load_file(str(ckpt_path / shard)))
            elif single_file.exists():
                state_dict = load_file(str(single_file))
            else:
                raise FileNotFoundError(f"No model.safetensors[.index.json] found in {ckpt_path}")
        elif ckpt_path.name.endswith(".index.json"):
            index = json.loads(ckpt_path.read_text())
            state_dict = {}
            for shard in sorted(set(index["weight_map"].values())):
                state_dict.update(load_file(str(ckpt_path.parent / shard)))
        else:
            state_dict = load_file(str(ckpt_path))
        target = model if args.init_checkpoint or args.use_write_lora else model.model
        missing, unexpected = target.load_state_dict(state_dict, strict=False)
        logger.info("Initialization missing keys: %s; unexpected keys: %s", missing, unexpected)
    return model


class SplitEarlyStopping(EarlyStoppingCallback):
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        key = args.metric_for_best_model
        if not key.startswith("eval_"):
            key = f"eval_{key}"
        if key in metrics:
            return super().on_evaluate(args, state, control, metrics, **kwargs)


INNER_METRICS = (
    ("inner_loss", "inner_loss", "mean"),
    ("inner_grad_norm", "inner_grad_norm_mean", "mean"),
    ("inner_energy_grad_norm", "inner_energy_grad_norm_mean", "mean"),
    ("inner_reconstruction_grad_norm", "inner_reconstruction_grad_norm_mean", "mean"),
    ("inner_grad_norm_max", "inner_grad_norm_max", "max"),
    ("inner_grad_norm_min", "inner_grad_norm_min", "min"),
    ("mem_norm_mean", "mem_norm_mean", "mean"),
    ("mem_norm_max", "mem_norm_max", "max"),
    ("mem_norm_min", "mem_norm_min", "min"),
    ("delta_mem_norm_mean", "delta_mem_norm_mean", "mean"),
    ("delta_mem_norm_max", "delta_mem_norm_max", "max"),
    ("delta_mem_norm_min", "delta_mem_norm_min", "min"),
)


def compute_passage_metrics(eval_prediction):
    counts, stats = eval_prediction.predictions
    metrics = compute_grouped_metrics(type("GroupedPrediction", (), {"predictions": counts})())
    stats = np.asarray(stats)
    for index, (name, _, reduction) in enumerate(INNER_METRICS):
        metrics[name] = float(getattr(np, reduction)(stats[:, index]))
    return metrics


class PassageTrainer(CustomTrainer):
    def __init__(self, *args, rouge_max_new_tokens=32, answer_stop_token_ids=None, gen_lora_l1_reg_coef=0.0, oom_retry=False, **kwargs):
        super().__init__(*args, **kwargs)
        # Our loss is passage-mean, never Trainer's token-count normalization.
        self.model_accepts_loss_kwargs = False
        self.rouge_max_new_tokens = rouge_max_new_tokens
        self.answer_stop_token_ids = answer_stop_token_ids
        self.gen_lora_l1_reg_coef = gen_lora_l1_reg_coef
        self._l1_log_totals = None
        from oom_retry import AdaptiveOOMStepper
        self._oom_stepper = AdaptiveOOMStepper() if oom_retry else None

    def _inner_training_loop(self, batch_size=None, *args, **kwargs):
        # Transformers 4.57 restores an old checkpoint batch size even when
        # auto-find is disabled. Honor the explicit new logical batch on resume.
        if self._oom_stepper is not None and not self.args.auto_find_batch_size:
            batch_size = self.args.train_batch_size
            self._train_batch_size = batch_size
            print(f'ADAPTIVE_LOGICAL_BATCH per_device={batch_size} '
                  f'accumulation={self.args.gradient_accumulation_steps}', flush=True)
        return super()._inner_training_loop(batch_size, *args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self._oom_stepper is not None:
            return self._oom_stepper(self, model, inputs, num_items_in_batch)
        return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.gen_lora_l1_reg_coef:
            from d2l_data import fast_lora_l1
            output = model(**inputs, return_mem=True)
            read_loss = output["loss"]
            penalty = fast_lora_l1(output["memory_state"])
            output["loss"] = read_loss + self.gen_lora_l1_reg_coef * penalty
            n = inputs["input_ids"]["context_input_ids"].size(0)
            totals = torch.stack((read_loss.detach()*n, penalty.detach()*n, penalty.new_tensor(n)))
            self._l1_log_totals = totals if self._l1_log_totals is None else self._l1_log_totals + totals
        else:
            output = model(**inputs)
        return (output["loss"], output) if return_outputs else output["loss"]

    def log(self, logs, start_time=None):
        if "loss" in logs and getattr(self,'_oom_stepper',None) is not None:
            logs["oom_retry_count"] = self._oom_stepper.retry_count
        if "loss" in logs and self._l1_log_totals is not None:
            totals = self.accelerator.reduce(self._l1_log_totals, reduction="sum")
            logs["read_loss"] = (totals[0]/totals[2]).item()
            logs["gen_lora_l1_norm"] = (totals[1]/totals[2]).item()
            logs["weighted_gen_lora_l1"] = self.gen_lora_l1_reg_coef * logs["gen_lora_l1_norm"]
            self._l1_log_totals = None
        return super().log(logs, start_time=start_time)

    def create_scheduler(self, num_training_steps, optimizer=None):
        # The legacy CustomTrainer extends the horizon by 1/0.9. Explicit
        # cosine runs should decay over the requested number of updates.
        if self.args.lr_scheduler_type == "cosine":
            return transformers.Trainer.create_scheduler(self, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        unwrapped = self.accelerator.unwrap_model(model)
        grad_mode = unwrapped.grad_mode
        # WRITE still needs gradients, but evaluation does not need a meta-graph.
        unwrapped.grad_mode = "none"
        rouge_enabled = self.rouge_max_new_tokens > 0
        try:
            with torch.no_grad(), self.compute_loss_context_manager():
                output = model(**inputs, return_mem=rouge_enabled)
        finally:
            unwrapped.grad_mode = grad_mode
        loss = output["loss"].detach()
        if prediction_loss_only:
            return loss, None, None
        grouped = inputs["input_ids"]
        counts = passage_metric_counts(
            output["predictions"], inputs["labels"], grouped["query_passage_indices"],
            grouped["context_input_ids"].size(0),
            label_shift=0 if unwrapped.memory_backend == "prefix" else 1,
        )
        if rouge_enabled:
            # Generation ROUGE-L: WRITE memory is already computed above, so the
            # extra cost is one cached decode pass over each question prefix.
            prefix, prefix_mask = build_left_padded_prefix(
                grouped["query_input_ids"], inputs["labels"],
                self.processing_class.pad_token_id,
            )
            with torch.no_grad(), self.compute_loss_context_manager():
                generated = unwrapped.greedy_generate_answers(
                    output["memory_state"], grouped["context_input_ids"],
                    prefix, prefix_mask,
                    query_passage_indices=grouped["query_passage_indices"],
                    max_new_tokens=self.rouge_max_new_tokens,
                    stop_token_ids=self.answer_stop_token_ids,
                )
            rouge = passage_rouge_f1_counts(
                generated, inputs["labels"], grouped["query_passage_indices"],
                grouped["context_input_ids"].size(0),
                self.processing_class, self.processing_class.pad_token_id,
            )
            counts = torch.cat((counts, rouge.to(device=counts.device, dtype=counts.dtype)), dim=1)
        # Return one row per passage, not variable numbers of QA rows. This also
        # avoids gathering full-vocabulary logits or truncating QAs as passages.
        # Repeat batch-level statistics per passage so means are weighted by
        # passage count and Trainer can gather them together across processes.
        stats = torch.stack([
            output["inner_loop_stats"][key].detach().to(device=counts.device, dtype=counts.dtype)
            for _, key, _ in INNER_METRICS
        ]).unsqueeze(0).expand(counts.size(0), -1)
        return loss, (counts.detach(), stats), counts.new_zeros((counts.size(0), 1))


def main():
    args = HfArgumentParser(ExperimentArgs).parse_args_into_dataclasses()[0]
    validate_args(args)
    accel = accelerate.Accelerator()
    if accel.num_processes not in (1, 2, 4):
        raise ValueError("This runner supports NP=1, NP=2 or NP=4; multi-GPU runs require a matched DDP smoke test")
    transformers.set_seed(args.seed)
    dataset = datasets.load_from_disk(args.data_path)
    required_splits = ("train", "validation", "question_holdout") if args.eval_heldout_questions else ("train", "validation")
    if not all(name in dataset and len(dataset[name]) for name in required_splits):
        raise ValueError("Expected nonempty train, validation, and question_holdout passage splits")
    tokenizer_name = args.pretrained_model or args.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    output = Path(args.exp_path)
    if accel.is_main_process:
        if output.exists() and any(output.iterdir()) and not (args.resume_from_checkpoint or args.eval_only):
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
        raise ValueError("total_batch_size must equal passages/device * processes * accumulation")
    args.total_batch_size = total_batch
    with (output / ("eval_config.json" if args.eval_only else "config.json")).open("w") as stream:
        json.dump({
            "cli_args": vars(args), "dataset_manifest": manifest,
            "loss_reduction": (f"mean_pairs(mean_answer_tokens({args.outer_objective}))" if args.dataset_format == "d2l_pair"
                               else f"mean_passages(mean_questions(mean_answer_tokens({args.outer_objective})))"),
            "kl_convention": "D2L unnormalized top16 soft CE; full student denominator; entropy omitted",
            "fast_lora_l1": {"coefficient": args.gen_lora_l1_reg_coef,
                             "reduction": "mean_slots(mean_abs(A) + mean_abs(B)); means include passage batch",
                             "scope": "final written fast memory, training only"},
            "metrics": (
                "teacher-forced answer-token accuracy, per-question exact token match"
                + (
                    f", generation ROUGE-L F1 (greedy, max_new_tokens={args.rouge_max_new_tokens}, "
                    "report-only; checkpoint selection uses metric_for_best_model)"
                    if args.rouge_max_new_tokens > 0 else ""
                )
            ),
            "batch_unit": "context_query_pairs" if args.dataset_format == "d2l_pair" else "passages", "mixed_precision": accel.mixed_precision,
            "accelerator_state": str(accel.state),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "versions": {
                "torch": torch.__version__, "transformers": transformers.__version__,
                "datasets": datasets.__version__, "accelerate": accelerate.__version__,
            },
        }, stream, indent=2)
    if args.dataset_format == "d2l_pair" and manifest.get("training_unit") != "context_query_pair":
        raise ValueError("Pair training requires a fresh flat dataset from prepare_d2l_pairs.py, not a capped QA pool")
    model = build_model(args, tokenizer)
    if args.fail_on_nonfinite:
        def guard_gradient(name):
            def check(gradient):
                if not bool(torch.isfinite(gradient).all()):
                    raise FloatingPointError(f"Nonfinite gradient before clipping: {name}")
                return gradient
            return check
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.register_hook(guard_gradient(name))
    training_args = TrainingArguments(
        output_dir=str(output), logging_dir=str(output), max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size or args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps, weight_decay=args.weight_decay,
        learning_rate=args.learning_rate, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler_type,
        gradient_checkpointing=args.use_gradient_checkpointing,
        bf16=accel.mixed_precision == "bf16", fp16=accel.mixed_precision == "fp16",
        eval_strategy="steps", save_strategy="steps", save_steps=args.eval_steps,
        eval_steps=args.eval_steps, logging_steps=args.logging_steps,
        report_to="tensorboard", metric_for_best_model=args.metric_for_best_model,
        load_best_model_at_end=not args.eval_only, greater_is_better=True,
        eval_on_start=not args.eval_only, remove_unused_columns=False,
        include_num_input_tokens_seen=False, save_total_limit=1,
        dataloader_num_workers=args.dataloader_num_workers, dataloader_pin_memory=True,
        seed=args.seed, label_names=["labels"],
    )
    evaluation = {"unseen_passages": dataset["validation"]}
    if args.eval_heldout_questions:
        evaluation["heldout_questions"] = dataset["question_holdout"]
    train_dataset = dataset["train"]
    if not args.eval_only and args.max_q_per_passage and args.dataset_format == "squad":
        with accel.main_process_first():
            train_dataset = limit_training_questions(train_dataset, args.max_q_per_passage, args.seed)
    from d2l_data import D2LCollator, D2LPairCollator, D2LPackedDataset, limit_d2l_questions
    if not args.eval_only and args.max_q_per_passage and args.dataset_format == "d2l":
        with accel.main_process_first():
            train_dataset = limit_d2l_questions(train_dataset, args.max_q_per_passage, args.seed)
    if not args.eval_only and args.pack_context_tokens > 0:
        if args.dataset_format != "d2l_pair":
            raise ValueError("pack_context_tokens currently requires dataset_format=d2l_pair")
        train_dataset = D2LPackedDataset(
            train_dataset, args.pack_context_tokens,
            sep_token_id=tokenizer.eos_token_id, max_queries=args.pack_max_queries,
            mix_d2l=args.pack_mix_d2l,
        )
        logger.info("Packed D2L train dataset: %d packed sequences (target=%d ctx tokens, max_q=%d, mix_d2l=%s)",
                    len(train_dataset), args.pack_context_tokens, args.pack_max_queries, args.pack_mix_d2l)
    if args.dataset_format == "d2l_pair":
        collator = D2LPairCollator(tokenizer, args.outer_objective)
    elif args.dataset_format == "d2l":
        collator = D2LCollator(tokenizer, args.outer_objective)
    else:
        collator = PassageQACollator(tokenizer, add_eos=args.add_eos)
    benchmark_callback = None
    if args.generation_eval_steps:
        from benchmark_eval import GenerationBenchmarkEvaluator, GenerationBenchmarkCallback
        benchmark_callback = GenerationBenchmarkCallback(GenerationBenchmarkEvaluator(
            args.generation_eval_data_root, args.generation_eval_steps,
            args.generation_eval_batch_size, args.generation_eval_max_new_tokens))
    trainer = PassageTrainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=evaluation,
        data_collator=collator, compute_metrics=compute_passage_metrics,
        processing_class=tokenizer, rouge_max_new_tokens=args.rouge_max_new_tokens,
        gen_lora_l1_reg_coef=args.gen_lora_l1_reg_coef,
        oom_retry=args.oom_retry,
        answer_stop_token_ids=list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None}),
        callbacks=[SplitEarlyStopping(early_stopping_patience=args.early_stopping_patience)]
                  + ([benchmark_callback] if benchmark_callback else [])
                  + [type("IlrWarmupStepCallback", (transformers.TrainerCallback,), {
                      "on_step_begin": lambda self, args, state, control, model=None, **kw: (
                          setattr(model.module if hasattr(model, "module") else model, "current_train_step", state.global_step)
                          if model is not None else None
                      )
                  })()],
    )
    if benchmark_callback:
        benchmark_callback.trainer = trainer
    if args.eval_only:
        if args.resume_from_checkpoint:
            trainer._load_from_checkpoint(args.resume_from_checkpoint)
    else:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    metrics = trainer.evaluate()
    trainer.save_metrics("all", metrics)
    trainer.state.save_to_json(output / "trainer_state.json")
    logger.info("Separate split metrics: %s", metrics)


if __name__ == "__main__":
    main()
