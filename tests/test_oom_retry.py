from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
import os
import shlex
import subprocess
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from oom_retry import AdaptiveOOMStepper,slice_pairs


class InjectBackwardOOM(torch.autograd.Function):
    pending=True
    calls=0
    target=1
    @staticmethod
    def forward(ctx,loss,weight,n):
        ctx.weight=weight;ctx.n=n
        return loss.clone()
    @staticmethod
    def backward(ctx,grad):
        if dist.get_rank()==0 and ctx.n==8:InjectBackwardOOM.calls+=1
        if dist.get_rank()==0 and InjectBackwardOOM.pending and ctx.n==8 and InjectBackwardOOM.calls==InjectBackwardOOM.target:
            InjectBackwardOOM.pending=False
            # Emulate partially accumulated backward gradients before the OOM.
            if ctx.weight.grad is None:ctx.weight.grad=torch.full_like(ctx.weight,100.)
            else:ctx.weight.grad.add_(100.)
            raise torch.OutOfMemoryError('injected partial-backward OOM on rank zero')
        return grad,None,None


def _distributed_worker(rank,world,rendezvous,fault_after):
    InjectBackwardOOM.target=fault_after
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,
        init_method='file://'+rendezvous,timeout=timedelta(seconds=30))
    try:
        model=DistributedDataParallel(torch.nn.Linear(1,1,bias=False))
        with torch.no_grad():model.module.weight.fill_(1.)
        sizes=[]
        class Trainer:
            state=SimpleNamespace(global_step=0)
            optimizer=SimpleNamespace()
            current_gradient_accumulation_steps=2
            _l1_log_totals=None
            accelerator=SimpleNamespace(distributed_type='MULTI_CPU',num_processes=world,
                is_main_process=rank==0,sync_gradients=False,unwrap_model=lambda m:m.module,
                backward=lambda loss:loss.backward())
            def _prepare_inputs(self,x):return x
            def compute_loss_context_manager(self):return nullcontext()
            def compute_loss(self,m,batch,**kwargs):
                x=batch['input_ids']['context_input_ids'];n=x.shape[0];sizes.append(n)
                torch.rand(n)  # a failed attempt must not consume RNG state
                loss=(m(x).squeeze(1)-batch['labels'][:,0]).square().mean()
                values=torch.tensor([loss.detach()*n,0.,n])
                self._l1_log_totals=values if self._l1_log_totals is None else self._l1_log_totals+values
                return InjectBackwardOOM.apply(loss,m.weight,n)
        trainer=Trainer();stepper=AdaptiveOOMStepper()
        x=torch.arange(1+rank*16,17+rank*16,dtype=torch.float32).reshape(-1,1)/10
        def batch(a,b):
            return {'input_ids':{'context_input_ids':x[a:b],'query_input_ids':x[a:b],
                'query_passage_indices':torch.arange(b-a)},'labels':2*x[a:b]}
        rng=torch.get_rng_state();generator=torch.Generator().set_state(rng);torch.rand(16,generator=generator)
        trainer.accelerator.sync_gradients=False;stepper(trainer,model,batch(0,8))
        trainer.accelerator.sync_gradients=True;stepper(trainer,model,batch(8,16))
        all_x=torch.arange(1,33,dtype=torch.float32)/10
        expected=-2*all_x.square().mean()
        torch.testing.assert_close(model.module.weight.grad.squeeze(),expected)
        assert trainer._l1_log_totals[2].item()==16  # no failed-attempt statistics
        assert torch.equal(torch.get_rng_state(),generator.get_state())
        assert stepper.retry_count==1
        assert sizes==([8,4,4,4,4] if fault_after==1 else [8,8,4,4])
        # The next optimizer update must return to 8, not stay at fallback 4.
        model.zero_grad();trainer.state.global_step=1;trainer._l1_log_totals=None;sizes.clear()
        trainer.accelerator.sync_gradients=False;stepper(trainer,model,batch(0,8))
        trainer.accelerator.sync_gradients=True;stepper(trainer,model,batch(8,16))
        assert sizes==[8,8]
        torch.testing.assert_close(model.module.weight.grad.squeeze(),expected)
    finally:dist.destroy_process_group()


@pytest.mark.parametrize('fault_after',[1,2])
def test_one_rank_partial_backward_oom_rolls_back_all_ranks_and_restores_batch8(tmp_path,fault_after):
    mp.spawn(_distributed_worker,args=(2,str(tmp_path/'rendezvous'),fault_after),nprocs=2,join=True)


def test_teacher_slicing_and_owner_remap():
    labels=torch.tensor([[-100,2,-100],[-100,3,4],[-100,5,-100]])
    inputs={'labels':labels,'input_ids':{'context_input_ids':torch.ones(3,2),
        'query_input_ids':torch.ones(3,3),'query_passage_indices':torch.arange(3),
        'read_teacher':{'logprobs':torch.arange(8).reshape(4,2),'indices':torch.arange(8).reshape(4,2)}}}
    sliced=slice_pairs(inputs,1,3)
    assert sliced['input_ids']['query_passage_indices'].tolist()==[0,1]
    assert sliced['input_ids']['read_teacher']['logprobs'].tolist()==[[2,3],[4,5],[6,7]]


def test_retry_flag_is_forwarded_without_fixed_fallback_batch():
    env={**os.environ,'DRY_RUN':'true','NP':'4','PER_DEVICE_BATCH_SIZE':'8',
        'TBS':'64','GRAD_ACC_STEPS':'2','OOM_RETRY':'true'}
    argv=shlex.split(subprocess.check_output(['bash','scripts/run_energygradmem_on_d2l.sh'],env=env,text=True).splitlines()[0])
    assert argv[argv.index('--oom_retry')+1]=='true'
    assert '--oom_fallback_batch_size' not in argv
    exp_path=argv[argv.index('--exp_path')+1]
    assert '_oomretry' in exp_path and '_oomretry4' not in exp_path


def test_oom_retry_halves_batch_until_fit_and_resets_next_update():
    sizes=[]
    limit=[2]
    class Trainer:
        state=SimpleNamespace(global_step=0)
        optimizer=SimpleNamespace()
        current_gradient_accumulation_steps=1
        _l1_log_totals=None
        accelerator=SimpleNamespace(distributed_type='NO',num_processes=1,
            is_main_process=True,sync_gradients=True,unwrap_model=lambda m:m,
            backward=lambda loss:loss.backward())
        def _prepare_inputs(self,x):return x
        def compute_loss_context_manager(self):return nullcontext()
        def compute_loss(self,m,batch,**kwargs):
            x=batch['input_ids']['context_input_ids'];n=x.shape[0];sizes.append(n)
            if n>limit[0]:
                raise torch.OutOfMemoryError(f'injected OOM at batch {n}')
            return (m(x).squeeze(1)-batch['labels'][:,0]).square().mean()
    model=torch.nn.Linear(1,1,bias=False)
    with torch.no_grad():model.weight.fill_(1.)
    x=torch.arange(1,9,dtype=torch.float32).reshape(-1,1)/10
    batch={'input_ids':{'context_input_ids':x,'query_input_ids':x,
           'query_passage_indices':torch.arange(8)},'labels':2*x}
    trainer=Trainer();stepper=AdaptiveOOMStepper()
    loss=stepper(trainer,model,batch)
    torch.testing.assert_close(loss,x.square().mean().detach())
    assert sizes==[8,4,2,2,2,2]
    assert stepper.retry_count==2
    trainer.state.global_step=1;model.zero_grad();sizes.clear();limit[0]=8
    stepper(trainer,model,batch)
    assert sizes==[8]
    assert stepper.retry_count==2


def test_oom_retry_fails_when_batch_size_one_does_not_fit():
    sizes=[]
    class Trainer:
        state=SimpleNamespace(global_step=0)
        optimizer=SimpleNamespace()
        current_gradient_accumulation_steps=1
        _l1_log_totals=None
        accelerator=SimpleNamespace(distributed_type='NO',num_processes=1,
            is_main_process=True,sync_gradients=True,unwrap_model=lambda m:m,
            backward=lambda loss:loss.backward())
        def _prepare_inputs(self,x):return x
        def compute_loss_context_manager(self):return nullcontext()
        def compute_loss(self,m,batch,**kwargs):
            n=batch['input_ids']['context_input_ids'].shape[0];sizes.append(n)
            raise torch.OutOfMemoryError(f'injected OOM at batch {n}')
    model=torch.nn.Linear(1,1,bias=False)
    x=torch.arange(1,5,dtype=torch.float32).reshape(-1,1)/10
    batch={'input_ids':{'context_input_ids':x,'query_input_ids':x,
           'query_passage_indices':torch.arange(4)},'labels':2*x}
    stepper=AdaptiveOOMStepper()
    with pytest.raises(torch.OutOfMemoryError,match='batch size 1'):
        stepper(Trainer(),model,batch)
    assert sizes==[4,2,1]
    assert model.weight.grad is None


def test_resume_honors_requested_batch8_instead_of_checkpoint_batch4(monkeypatch):
    from run_gradmemgpt_on_squad_ext import PassageTrainer
    from run_gradmemgpt_on_squad import CustomTrainer
    captured=[]
    monkeypatch.setattr(CustomTrainer,'_inner_training_loop',lambda self,batch_size,*a,**k:captured.append(batch_size))
    trainer=SimpleNamespace(_oom_stepper=AdaptiveOOMStepper(),_train_batch_size=4,
        args=SimpleNamespace(auto_find_batch_size=False,train_batch_size=8,gradient_accumulation_steps=2))
    # super() requires a real instance, but no model initialization is needed.
    obj=object.__new__(PassageTrainer)
    obj.__dict__.update(trainer.__dict__)
    PassageTrainer._inner_training_loop(obj,batch_size=4)
    assert captured==[8] and obj._train_batch_size==8
