from types import SimpleNamespace
import pytest
import torch
from d2l_data import fast_lora_l1


def test_factor_l1_is_context_and_slot_mean_with_gradients():
    a=torch.tensor([[[1.,-3.]],[[2.,-2.]]],requires_grad=True)
    b=torch.tensor([[[4.]],[[6.]]],requires_grad=True)
    c=torch.full((2,1,1),2.,requires_grad=True)
    d=torch.zeros(2,1,1,requires_grad=True)
    penalty=fast_lora_l1({'lora_mem':{0:(a,b),1:(c,d)}})
    torch.testing.assert_close(penalty,torch.tensor(4.5))
    penalty.backward()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0 and c.grad.abs().sum()>0
    torch.testing.assert_close(fast_lora_l1({'lora_mem':{0:(a.repeat(3,1,1),b.repeat(3,1,1)),1:(c.repeat(3,1,1),d.repeat(3,1,1))}}),penalty)


def test_trainer_adds_l1_to_outer_loss_without_detaching():
    from run_gradmemgpt_on_squad_ext import PassageTrainer
    a=torch.ones(2,2,2,requires_grad=True)
    b=torch.full((2,2,2),2.,requires_grad=True)
    read=torch.tensor(5.,requires_grad=True)
    class Model:
        def __call__(self,**kwargs):
            assert kwargs['return_mem']
            return {'loss':read,'memory_state':{'lora_mem':{0:(a,b)}}}
    trainer=SimpleNamespace(gen_lora_l1_reg_coef=.1,_l1_log_totals=None)
    loss=PassageTrainer.compute_loss(trainer,Model(),{'input_ids':{'context_input_ids':torch.ones(2,3,dtype=torch.long)}})
    torch.testing.assert_close(loss,torch.tensor(5.3))
    loss.backward()
    assert a.grad.abs().sum()>0 and b.grad.abs().sum()>0
    torch.testing.assert_close(trainer._l1_log_totals,torch.tensor([10.,6.,2.]))


def test_cosine_uses_requested_horizon_and_warmup(tmp_path):
    from transformers import TrainingArguments
    from run_gradmemgpt_on_squad_ext import PassageTrainer
    args=TrainingArguments(output_dir=str(tmp_path),use_cpu=True,report_to=[],
                           learning_rate=1e-4,lr_scheduler_type='cosine',warmup_steps=100,max_steps=20000)
    trainer=PassageTrainer(model=torch.nn.Linear(1,1),args=args)
    trainer.create_optimizer()
    schedule=trainer.create_scheduler(20000)
    f=schedule.lr_lambdas[0]
    assert f(0)==0 and f(100)==pytest.approx(1.) and f(20000)==pytest.approx(0.)
    assert 0<f(10000)<1


def test_written_memory_l1_reaches_energy_writer_through_write():
    from transformers import GPT2Config
    from grad_memgpt import GradMemGPT,GradMemGPTConfig
    torch.manual_seed(4)
    base=GPT2Config(vocab_size=32,n_embd=16,n_layer=1,n_head=2,n_positions=32,
                    pad_token_id=0,bos_token_id=1,eos_token_id=2,
                    resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)
    model=GradMemGPT(GradMemGPTConfig(base_config=base,memory_backend='lora',
        lora_mem_placement='between_layers',lora_mem_r=2,lora_mem_alpha=4,
        K=1,lr=.4,grad_mode='second',write_objective='energy',freeze_backbone=True,
        attn_implementation='eager'))
    output=model(input_ids={'context_input_ids':torch.tensor([[1,3,4],[1,5,6]]),
                            'query_input_ids':torch.tensor([[1,7,8],[1,9,10]]),
                            'query_passage_indices':torch.tensor([0,1])},
                 labels=torch.tensor([[-100,-100,8],[-100,-100,10]]),return_mem=True)
    loss=fast_lora_l1(output['memory_state'])
    parameters=[p for n,p in model.named_parameters() if 'energy_head' in n]
    gradients=torch.autograd.grad(loss,parameters,allow_unused=True)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients)
