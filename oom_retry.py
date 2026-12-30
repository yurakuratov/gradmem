"""Transactional flat-pair microbatch OOM retry with explicit DDP gradient sync.

All forward/backward work is local until every rank reports success. A failing
attempt restores accumulated gradients, RNG and loss-log totals on every rank.
Only the affected optimizer update uses fallback chunks; the next tries the
configured full batch again. The logical batch and accumulation stay unchanged.
"""
from contextlib import nullcontext
import gc
import random

import numpy as np
import torch
import torch.distributed as dist


def slice_pairs(inputs, start, end):
    grouped = inputs['input_ids']
    n = inputs['labels'].shape[0]
    owners = grouped['query_passage_indices']
    if owners.numel()!=n or not torch.equal(owners,torch.arange(n,device=owners.device)):
        raise ValueError('OOM retry requires independent flat context/query pairs')
    data = {key:value[start:end] for key,value in grouped.items() if key!='read_teacher'}
    data['query_passage_indices'] = torch.arange(end-start,device=owners.device)
    if 'read_teacher' in grouped:
        counts = inputs['labels'][:,1:].ne(-100).sum(1)
        a,b = int(counts[:start].sum()),int(counts[:end].sum())
        data['read_teacher'] = {key:value[a:b] for key,value in grouped['read_teacher'].items()}
    return {**inputs,'input_ids':data,'labels':inputs['labels'][start:end]}


def _rng_snapshot(device):
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def _restore_rng(state,device):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    if state[3] is not None:torch.cuda.set_rng_state(state[3],device)


def synchronize_gradients(parameters,world):
    """Average accumulated grads in bounded buckets; preserve truly unused grads."""
    if world==1:return
    device=parameters[0].device
    present=torch.tensor([p.grad is not None for p in parameters],device=device,dtype=torch.int32)
    dist.all_reduce(present,op=dist.ReduceOp.SUM)
    active=[p for p,used in zip(parameters,present.tolist()) if used]
    # All ranks construct the same buckets, even when a parameter was locally unused.
    buckets=[];bucket=[];size=0;kind=None
    for p in active:
        signature=(p.dtype,p.device)
        if bucket and (signature!=kind or size+p.numel()*p.element_size()>25*1024**2):
            buckets.append(bucket);bucket=[];size=0
        bucket.append(p);kind=signature;size+=p.numel()*p.element_size()
    if bucket:buckets.append(bucket)
    for bucket in buckets:
        flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in bucket])
        dist.all_reduce(flat,op=dist.ReduceOp.SUM);flat.div_(world)
        offset=0
        for p in bucket:
            if p.grad is None:p.grad=torch.empty_like(p)
            p.grad.copy_(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()


class AdaptiveOOMStepper:
    def __init__(self):
        self.fallback_step=None
        self.fallback_chunk=None
        self.retry_count=0

    @staticmethod
    def _attempt(trainer,wrapped,unwrapped,inputs,chunk_size,num_items):
        n=inputs['labels'].shape[0]
        total=inputs['labels'].new_zeros((),dtype=torch.float32)
        try:
            # Bypass DDP's forward collectives and disable its autograd reducer.
            # Synchronize manually only after every rank completed local backward.
            with wrapped.no_sync() if hasattr(wrapped,'no_sync') else nullcontext():
                for start in range(0,n,chunk_size):
                    end=min(n,start+chunk_size)
                    batch=inputs if start==0 and end==n else slice_pairs(inputs,start,end)
                    with trainer.compute_loss_context_manager():
                        loss=trainer.compute_loss(unwrapped,batch,num_items_in_batch=num_items)
                    loss=loss*((end-start)/n)/trainer.current_gradient_accumulation_steps
                    trainer.accelerator.backward(loss)
                    total+=loss.detach()
            return 0,total,None
        except Exception as error:
            oom=isinstance(error,torch.OutOfMemoryError) or 'CUDA out of memory' in str(error)
            # Return strings only: retaining the exception/traceback would retain
            # failed autograd graphs and prevent memory recovery.
            return 1 if oom else 2,None,f'{type(error).__name__}: {error}'

    def __call__(self,trainer,wrapped,inputs,num_items=None):
        accelerator=trainer.accelerator
        if str(accelerator.distributed_type).split('.')[-1] not in ('NO','MULTI_GPU','MULTI_CPU'):
            raise ValueError('Adaptive OOM retry supports plain single-device/DDP training, not sharded optimizers')
        wrapped.train()
        if hasattr(trainer.optimizer,'train'):trainer.optimizer.train()
        inputs=trainer._prepare_inputs(inputs)
        model=accelerator.unwrap_model(wrapped)
        parameters=[p for p in model.parameters() if p.requires_grad]
        if not parameters:raise ValueError('No trainable parameters')
        device=parameters[0].device
        world=accelerator.num_processes
        if world>1 and not dist.is_initialized():raise RuntimeError('DDP process group is not initialized')
        # Allocate the tiny coordination tensor before a potentially full CUDA heap.
        flag=torch.zeros((),device=device,dtype=torch.int32)
        previous=[p.grad.detach().clone() if p.grad is not None else None for p in parameters]
        rng=_rng_snapshot(device)
        old_logs=getattr(trainer,'_l1_log_totals',None)
        old_logs=old_logs.clone() if old_logs is not None else None
        step=trainer.state.global_step
        full=inputs['labels'].shape[0]
        latched=getattr(self,'latched_chunk',None)
        base_chunk=min(full,latched) if latched is not None else full
        chunk=self.fallback_chunk if self.fallback_step==step else base_chunk
        had_oom_this_call=False
        while True:
            status,loss,error=self._attempt(trainer,wrapped,model,inputs,chunk,num_items)
            flag.fill_(status)
            if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
            status=int(flag.item())
            if status==0:break
            # Roll back only this logical microbatch, retaining any earlier
            # accumulated microbatches in the same optimizer update.
            for p,saved in zip(parameters,previous):
                p.grad=None if saved is None else saved.clone()
            trainer._l1_log_totals=None if old_logs is None else old_logs.clone()
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            _restore_rng(rng,device)
            if status==2:
                raise RuntimeError('Coordinated training failure: '+(error or 'non-OOM error on another rank'))
            next_chunk=chunk//2
            if next_chunk<1:
                raise torch.OutOfMemoryError('OOM also at batch size 1; update not applied: '+(error or 'another rank'))
            had_oom_this_call=True
            self.retry_count+=1;self.fallback_step=step;self.fallback_chunk=next_chunk
            if accelerator.is_main_process:
                print(f'OOM_UPDATE_RETRY step={step+1} full_batch={full} failed_batch={chunk} '
                      f'next_batch={next_chunk} retries={self.retry_count}; '
                      f'same pairs, gradients and RNG restored',flush=True)
            chunk=next_chunk
        if had_oom_this_call:
            if getattr(self,'_last_oom_step',None)!=step:
                self._last_oom_step=step
                self._consecutive_oom_steps=getattr(self,'_consecutive_oom_steps',0)+1
            if getattr(self,'_consecutive_oom_steps',0)>=3 and (latched is None or chunk<latched):
                self.latched_chunk=chunk
                if accelerator.is_main_process:
                    print(f'OOM_LATCHED_BATCH_SIZE step={step+1} latched_batch={chunk} '
                          f'(after {self._consecutive_oom_steps} consecutive OOM steps)',flush=True)
        elif latched is None and getattr(self,'_last_oom_step',None)!=step:
            self._consecutive_oom_steps=0
        if accelerator.sync_gradients:
            synchronize_gradients(parameters,world)
        return loss
