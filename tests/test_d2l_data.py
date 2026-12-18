from types import SimpleNamespace
import pytest
import torch
from d2l_data import D2LCollator, top16_token_losses


def row():
    return {'ctx_ids': [1, 21, 22], 'input_ids': [[1, 7, 8, 9], [1, 6, 5]],
            'response_start_end': [[2, 4], [2, 3]],
            'logprobs_vals': [[[-3.] * 16] * 2, [[-3.] * 16]],
            'logprobs_indices': [[list(range(16))] * 2, [list(range(16))]]}


def test_grouping_masking_and_exact_tokens():
    batch = D2LCollator(SimpleNamespace(pad_token_id=0), 'kl')([row(), row()])
    assert batch['input_ids']['query_passage_indices'].tolist() == [0, 0, 1, 1]
    assert batch['input_ids']['context_input_ids'].shape[0] == 2
    assert batch['labels'].tolist() == [[-100, -100, 8, 9], [-100, -100, 5, -100]] * 2
    assert batch['input_ids']['query_input_ids'][0].tolist() == [1, 7, 8, 9]
    assert batch['input_ids']['read_teacher']['logprobs'].shape == (6, 16)


def test_ce_does_not_need_logits_and_does_not_add_eos():
    sample = row()
    del sample['logprobs_vals'], sample['logprobs_indices']
    batch = D2LCollator(SimpleNamespace(pad_token_id=0), 'ce', 1)([sample])
    assert 'read_teacher' not in batch['input_ids']
    assert batch['labels'].tolist() == [[-100, -100, 8, 9]]


def test_top16_matches_dense_soft_ce_and_causal_mask_gradient():
    torch.manual_seed(1)
    logits = torch.randn(2, 4, 24, requires_grad=True)
    labels = torch.tensor([[-100, -100, 8, 9], [-100, -100, 5, -100]])
    valid = labels[:, 1:] != -100
    teacher = {'logprobs': torch.full((3, 16), -3.), 'indices': torch.arange(16).expand(3, -1)}
    actual = top16_token_losses(logits[:, :-1], valid, teacher)
    target = torch.zeros(3, 24).scatter(1, teacher['indices'], teacher['logprobs'].exp())
    expected = -(target * logits[:, :-1][valid].log_softmax(-1)).sum(-1)
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual.sum(), logits)
    assert grad[:, -1].eq(0).all()
    assert grad[0, 0].eq(0).all()  # prompt token is not supervised
    assert grad[0, 1].abs().sum() > 0  # predicts first answer token at position 2
    assert grad[..., 16:].abs().sum() > 0  # denominator uses full vocabulary


def test_invalid_response_bounds_and_logits_fail():
    sample = row()
    sample['response_start_end'][0] = [0, 4]
    with pytest.raises(ValueError, match='bounds'):
        D2LCollator(SimpleNamespace(pad_token_id=0))([sample])
    sample = row()
    sample['logprobs_vals'][0] = [[-3.] * 16]
    with pytest.raises(ValueError, match='shape'):
        D2LCollator(SimpleNamespace(pad_token_id=0), 'kl')([sample])


def test_training_question_cap_preserves_logits_alignment():
    from datasets import Dataset
    from d2l_data import limit_d2l_questions
    original = Dataset.from_list([row(), row()])
    selected = limit_d2l_questions(original, 1, 143)
    assert selected[:] == limit_d2l_questions(original, 1, 143)[:]
    for before, after in zip(original, selected):
        assert len(after['input_ids']) == 1
        i = before['input_ids'].index(after['input_ids'][0])
        for field in ('response_start_end', 'logprobs_vals', 'logprobs_indices'):
            assert after[field][0] == before[field][i]


def test_kl_forward_preserves_second_order_write_gradient():
    from transformers import GPT2Config
    from grad_memgpt import GradMemGPT, GradMemGPTConfig
    torch.manual_seed(7)
    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2,
                        n_positions=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                        resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
    model = GradMemGPT(GradMemGPTConfig(
        base_config=config, memory_backend='prefix', n_mem_tokens=2,
        K=1, K_sampling=False, lr=0.4, grad_mode='second',
        write_objective='energy', freeze_backbone=True, attn_implementation='eager',
    ))
    batch = D2LCollator(SimpleNamespace(pad_token_id=0), 'kl')([row(), row()])
    output = model(**batch)
    assert torch.isfinite(output['loss'])
    output['loss'].backward()
    grads = [p.grad for n,p in model.named_parameters() if 'energy' in n and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_grouped_kl_averages_questions_then_passages():
    from grad_memgpt import GradMemGPT
    torch.manual_seed(7)
    logits = torch.randn(3, 4, 24, requires_grad=True)
    labels = torch.tensor([[-100, -100, 8, 9], [-100, -100, 5, -100], [-100, 4, 6, 8]])
    valid = labels[:, 1:] != -100
    teacher = {'logprobs': torch.full((6,16),-3.), 'indices': torch.arange(16).expand(6,-1)}
    owner = SimpleNamespace(read_loss_alignment='causal', memory_backend='lora', read_focal_gamma=0.)
    read_batch = {'label_shift':1, 'query_passage_indices':torch.tensor([0,0,1]), 'num_passages':2}
    loss = GradMemGPT._compute_read_target_loss(owner, logits, read_batch, labels, teacher)
    per_token = top16_token_losses(logits[:, :-1], valid, teacher)
    q0, q1, q2 = per_token[:2].mean(), per_token[2], per_token[3:].mean()
    torch.testing.assert_close(loss, ((q0+q1)/2+q2)/2)


def test_official_collator_keeps_context_out_of_read():
    from d2l_data import D2LSquadCollator
    class Tokenizer:
        pad_token_id = 0
        def __init__(self):
            self.calls = []
        def apply_chat_template(self, messages, **kwargs):
            self.calls.append(messages)
            assert 'system_message' in kwargs['chat_template']
            return [1, 5, 6]
        def encode(self, text, **kwargs):
            return [8, 9]
        def convert_tokens_to_ids(self, text):
            assert text == '<end_of_turn>'
            return 107
    tokenizer = Tokenizer()
    batch = D2LSquadCollator(tokenizer)([{'context':'secret passage', 'qas':[
        {'question':'When?', 'answers':{'text':['yesterday']}}]}])
    assert tokenizer.calls[0][-1]['content'] == 'secret passage'
    assert 'secret passage' not in tokenizer.calls[1][-1]['content']
    assert 'Question: When?' in tokenizer.calls[1][-1]['content']
    assert batch['labels'].tolist() == [[-100,-100,-100,8,9,107]]


def test_generation_honors_explicit_stop_tokens():
    from transformers import GPT2Config
    from grad_memgpt import GradMemGPT, GradMemGPTConfig
    model = GradMemGPT(GradMemGPTConfig(
        base_config=GPT2Config(vocab_size=32,n_embd=16,n_layer=1,n_head=2,
                              n_positions=32,pad_token_id=0,bos_token_id=1,eos_token_id=2),
        memory_backend='prefix',n_mem_tokens=2,K=0,attn_implementation='eager',
    )).eval()
    context = torch.tensor([[1, 3, 4]])
    query = torch.tensor([[1, 5]])
    output = model(input_ids={'context_input_ids':context,'query_input_ids':query},return_mem=True)
    generated = model.greedy_generate_answers(output['memory_state'],context,query,torch.ones_like(query),
                                              max_new_tokens=5,stop_token_ids=list(range(32)))
    assert generated.tolist() == [[0]]


def test_d2l_launcher_has_matched_frozen_k1_fp32_defaults():
    import os
    import shlex
    import subprocess
    env = {**os.environ, 'DRY_RUN':'true', 'OUTER_OBJECTIVE':'kl', 'DATASET_FORMAT':'d2l'}
    output = subprocess.check_output(['bash', 'scripts/run_energygradmem_on_d2l.sh'], env=env, text=True)
    argv = shlex.split(output.splitlines()[0])
    def argument(name):
        return argv[argv.index(name)+1]
    for key, value in {'--num_processes':'1', '--mixed_precision':'no', '--dataset_format':'d2l',
                       '--outer_objective':'kl', '--K':'1', '--K_sampling':'false', '--inner_lr':'0.4',
                       '--freeze_backbone':'true', '--lora_mem_r':'16',
                       '--lora_mem_placement':'between_layers', '--total_batch_size':'64',
                       '--add_eos':'false'}.items():
        assert argument(key) == value
    assert '_d2l_kl_no_' in argument('--exp_path')


@pytest.mark.parametrize('objective',['ce','kl'])
@pytest.mark.parametrize('processes,accumulation', [(2,4),(4,2)])
def test_multi_gpu_one_question_launcher_batch_math(objective,processes,accumulation):
    import os
    import shlex
    import subprocess
    env={**os.environ,'DRY_RUN':'true','DATASET_FORMAT':'d2l','OUTER_OBJECTIVE':objective,'NP':str(processes),
         'PER_DEVICE_BATCH_SIZE':'8','TBS':'64','GRAD_ACC_STEPS':str(accumulation),
         'MAX_Q_PER_PASSAGE':'1','LORA_MEM_R':'8','LORA_MEM_ALPHA':'16'}
    output=subprocess.check_output(['bash','scripts/run_energygradmem_on_d2l.sh'],env=env,text=True)
    argv=shlex.split(output.splitlines()[0])
    def arg(key): return argv[argv.index(key)+1]
    assert arg('--num_processes')==str(processes)
    assert arg('--config_file')=='accelerate_multi_gpu.yaml'
    assert arg('--per_device_batch_size')=='8'
    assert arg('--gradient_accumulation_steps')==str(accumulation)
    assert arg('--total_batch_size')=='64'
    assert arg('--max_q_per_passage')=='1'
    assert arg('--outer_objective')==objective
    assert 'r8a16_' in arg('--exp_path') and arg('--exp_path').endswith('maxq1/run_1')


def test_heldout_evaluation_switch_is_forwarded_and_named():
    import os, shlex, subprocess
    env={**os.environ,'DRY_RUN':'true','EVAL_HELDOUT_QUESTIONS':'false',
         'PER_DEVICE_EVAL_BATCH_SIZE':'4','NP':'4','TBS':'64',
         'PER_DEVICE_BATCH_SIZE':'8','GRAD_ACC_STEPS':'2'}
    result=subprocess.check_output(['bash','scripts/run_energygradmem_on_d2l.sh'],env=env,text=True)
    argv=shlex.split(result.splitlines()[0])
    assert argv[argv.index('--eval_heldout_questions')+1]=='false'
    assert argv[argv.index('--per_device_eval_batch_size')+1]=='4'
    assert '_noqholdout' in argv[argv.index('--exp_path')+1]
