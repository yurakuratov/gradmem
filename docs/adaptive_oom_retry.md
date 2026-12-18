# Per-update OOM retry for flat-pair training

Set `OOM_RETRY=true OOM_FALLBACK_BATCH_SIZE=<chunk>` with a per-device batch
larger than `<chunk>` and the normal gradient accumulation. The logical batch
and accumulation stay unchanged. Effective batch stays the same when a lower
chunk size is used. If any rank reports an OOM, all ranks roll back the failed
logical microbatch's gradients, RNG state and loss-log counters, then replay its
**same examples** in weighted chunks of `<chunk>`. Earlier accumulated
microbatches are retained. The rest of that optimizer update uses chunks of
`<chunk>`, and the next update retries the full per-device batch. No example is
skipped.

Local forward/backward work bypasses DDP collectives and runs under `no_sync`.
Only after all ranks report success are accumulated gradients explicitly averaged
in bounded buckets. This avoids a peer hanging in backward if another rank OOMs.
Unused gradients remain unused globally. Non-OOM failures are coordinated and
raised; another OOM at the fallback chunk size fails the update rather than
silently dropping it. The original Trainer path is unchanged when the option is
disabled.

The retry currently requires flat D2L pairs and a plain single-device/DDP
optimizer, not DeepSpeed or other sharded optimizers. Intended models use
stateless normalization; arbitrary mutable forward buffers are not rolled back.
`OOM_UPDATE_RETRY` messages record events; `oom_retry_count` is logged with losses.

Validation batch size is independent of the training batch size. The original
optimizer, scheduler and all-rank RNG states are restored from a complete
checkpoint. Any batch/accumulation combination with the same logical batch covers
the same number of pairs per update.
