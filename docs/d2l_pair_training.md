# Flat context-query D2L training

New `scripts/run_energygradmem_on_d2l.sh` launches default to
`DATASET_FORMAT=d2l_pair`: one released QA per dataset row, one independent
WRITE state per row, and pair-mean loss. Repeated contexts are not merged.
There is no four-QA pool, per-context QA cap, fixed QA selection, or question
holdout. All length-eligible QAs from every downloaded training shard are used.

Prepare from the original release, **not** from an older capped dataset:

```bash
python prepare_d2l_pairs.py --source ./data/d2l \
 --official-squad ./data/squad --output ./data/d2l_gemma_allpairs_c256_native_v2 \
 --max-context-tokens 256 --max-read-tokens 0 --validation-source released --eval-examples 1024 --seed 143
```

Training uses all eligible native training-shard pairs. Regular validation uses
the released `_val_` shards (1024 pair examples by default); any matching contexts
are excluded from training. No artificial 10% training holdout is discarded. Training has no 250k-context
subset limit. Only the context is capped at 256 tokens; max-read-tokens=0 preserves full released QAs. The actual pair
counts are recorded in `split_manifest.json`; epochs must use those pair counts,
not the old number of passages. Both CE and released top-16 distillation work.

For the full-data preset use `scripts/run_d2l_pairs_full.sh`. It inherits
all controls from the full-run launcher, prepares the flat dataset if missing,
and smoke-tests the actual pair collator before training. Set the normal GPU,
batch, precision, optimizer and generation-evaluation environment controls as
usual. Batch 64 now means 64 context-query pairs. The historical
`run_d2l_rank8_full.sh` preset explicitly retains grouped format unless overridden;
old snapshots and existing jobs keep their original interpretation.

Flat runs refuse capped/grouped datasets. No running experiment is automatically
converted or restarted by this code change.
