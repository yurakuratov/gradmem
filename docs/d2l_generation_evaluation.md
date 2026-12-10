# D2L generation benchmarks

Install the optional scoring dependency with `python -m pip install -r requirements-eval.txt`.

Enable the independent benchmark schedule in the existing D2L launcher:

```bash
GENERATION_EVAL_STEPS=5000 \
GENERATION_EVAL_DATA_ROOT=./data \
GENERATION_EVAL_BATCH_SIZE=4 \
GENERATION_EVAL_MAX_NEW_TOKENS=256 \
EVAL_STEPS=250 EVAL_HELDOUT_QUESTIONS=false \
bash scripts/run_energygradmem_on_d2l.sh
```

All ordinary training settings still come from that launcher. The generation
option defaults to disabled (`GENERATION_EVAL_STEPS=0`). Its interval does not
need to be a multiple of the regular evaluation interval. It runs after optimizer
updates and does not change checkpoint selection or early stopping. On resume,
optimizer steps remain absolute (e.g. the next benchmark after step 2250 is 5000).

The data root must contain Hugging Face DatasetDict directories saved with
`save_to_disk`: `squad` from `load_dataset("squad")`, `drop` from
`load_dataset("ucinlp/drop")`, and `ropes` from `load_dataset("allenai/ropes")`.
Every labeled **validation** question is evaluated: normally 10,570 SQuAD,
9,535 DROP and 1,688 ROPES questions. There is no 256-token context filter,
truncation, random sampling or question cap. ROPES test labels are hidden, so
its complete labeled validation split is used. Missing labels fail explicitly.

Each passage is written once; all its questions are answered from memory,
without context in READ. Gemma uses D2L's chat template and answer-only prompt.
Other tokenizers use the existing raw grouped-QA prompt. Generation is greedy,
stopping on EOS/end-of-turn or the configured output-token limit. The batch-size
option controls **questions per generation READ**, with one passage per WRITE;
it is independent of the teacher-forced evaluation batch size.

Metrics, macro-averaged over all questions, are logged separately per dataset:

- `exact_match`: best-reference SQuAD-normalized exact string match.
- `strict_exact_match`: literal exact string match after trimming whitespace.
- `rouge_l_f1`: genuine longest-common-subsequence ROUGE-L F1, Porter stemming,
  best reference. It is an absolute score, not normalized by full-context Gemma.
- `d2l_bow_f1`: the released D2L evaluator's normalization and multiset word F1,
  best reference. Word order does not matter; duplicate words count.
- `avg_generation_tokens`: generated answer tokens, excluding stop/padding.
- `avg_generation_words`: whitespace-separated words in decoded answers.

SQuAD keeps all reference strings; ROPES has its single reference. DROP uses
HF `answers_spans.spans` as reference candidates, matching D2L's released
reference policy. These are **text-answer metrics**, not DROP's native
multi-span set-matching evaluation; the span-reference caveat also applies to
D2L. No claim is made that these reproduce DROP's native leaderboard scorer.

The model's train/eval and inner-loop gradient modes are restored after each
benchmark. In distributed training, passages are partitioned across ranks and
score sums/counts are reduced globally. Coverage is checked against every
question in the source validation sets. Files are saved under
`<run>/generation_eval/step-005000/`: per-rank answer JSONL, one summary JSON
per dataset, and `aggregate.json` with the metric protocol. Scalar names start
with `eval_generation_squad_`, `eval_generation_drop_`, or
`eval_generation_ropes_`.

For an existing checkpoint, independently of training:

```bash
accelerate launch --num_processes 4 --mixed_precision bf16 \
  --config_file accelerate_multi_gpu.yaml \
  -m analysis_tools.benchmark_generation_eval \
  --checkpoint /path/to/checkpoint-5000 --data-root ./data \
  --output-dir ./runs/benchmark_checkpoint5000 --batch-size 4 --max-new-tokens 256
```

The output directory must be new or empty. `scripts/smoke_benchmark_eval.py`
checks the distributed generation path on eight real validation rows per dataset;
that deliberately small fixture is only a smoke test, never a full-set result.

Scoring provenance: SakanaAI/doc-to-lora `src/ctx_to_lora/eval_utils.py`
(`humanize_str`, `normalize_answer`, `compute_qa_f1_score`) and MIT license.
