from types import SimpleNamespace
import os
import shlex
import subprocess
import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from d2l_data import D2LPairCollator
from prepare_d2l import context_key
from prepare_d2l_pairs import prepare


def pair(token=5):
    return {'ctx_ids':[1,21,22], 'input_ids':[1,7,token], 'response_start_end':[2,3],
            'logprobs_vals':[[-3.]*16], 'logprobs_indices':[list(range(16))]}


def test_same_context_pairs_have_independent_write_rows_and_aligned_targets():
    batch=D2LPairCollator(SimpleNamespace(pad_token_id=0),'kl')([pair(5),pair(6)])
    assert batch['input_ids']['query_passage_indices'].tolist()==[0,1]
    assert batch['input_ids']['context_input_ids'].shape==(2,3)
    assert batch['labels'].tolist()==[[-100,-100,5],[-100,-100,6]]
    assert batch['input_ids']['read_teacher']['logprobs'].shape==(2,16)
    with pytest.raises(ValueError,match='capped pool'):
        D2LPairCollator(SimpleNamespace(pad_token_id=0))([dict(pair(),input_ids=[[1,7,5]])])


def test_prepare_keeps_all_seven_qas_single_qa_and_repeated_context_rows(tmp_path):
    root=tmp_path/'raw/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0/fw_qa_v2/train'
    root.mkdir(parents=True)
    rows=[]
    for i in range(120):
        n=1 if i==0 else 7
        rows.append({'ctx_ids':[1,100+i], 'input_ids':[[1,4,10+j] for j in range(n)],
                     'response_start_end':[[2,3]]*n,'logprobs_vals':[[[-3.]*16]]*n,
                     'logprobs_indices':[[list(range(16))]]*n})
    rows.append({'ctx_ids':[1,100], 'input_ids':[[1,4,30]], 'response_start_end':[[2,3]],
                 'logprobs_vals':[[[-3.]*16]],'logprobs_indices':[[list(range(16))]]})
    pq.write_table(pa.Table.from_pylist(rows),root/'part.parquet')
    class Tokenizer:
        def decode(self, ids, **kwargs):return f'context-{ids[-1]}'
    out=tmp_path/'prepared'
    manifest=prepare(tmp_path/'raw',out,{'context-101'},Tokenizer(),eval_examples=1000,validation_source='hash')
    ds=datasets.load_from_disk(str(out))
    expected=sum(len(row['input_ids']) for row in rows if row['ctx_ids'] != [1,101]
                 and int(context_key(row['ctx_ids'])[:16],16)%10 != 0)
    assert len(ds['train'])==expected
    assert set(ds)=={'train','validation'}
    assert manifest['qa_pool'] is None and manifest['qa_cap_per_context'] is None
    train_contexts={tuple(x) for x in ds['train']['ctx_ids']}
    val_contexts={tuple(x) for x in ds['validation']['ctx_ids']}
    assert train_contexts.isdisjoint(val_contexts)
    assert (1,101) not in train_contexts|val_contexts
    all_rows=[row for split in ds.values() for row in split]
    assert [row['input_ids'] for row in all_rows if row['ctx_ids']==[1,100]]==[[1,4,10],[1,4,30]]
    assert all(isinstance(row['input_ids'][0],int) for row in all_rows)
    for row in all_rows:
        assert len(row['logprobs_vals'])==row['response_start_end'][1]-row['response_start_end'][0]


def test_new_launcher_defaults_to_pairs_and_no_question_cap():
    env={**os.environ,'DRY_RUN':'true'}
    argv=shlex.split(subprocess.check_output(['bash','scripts/run_energygradmem_on_d2l.sh'],env=env,text=True).splitlines()[0])
    for flag,value in {'--dataset_format':'d2l_pair','--max_q_per_passage':'0',
        '--eval_heldout_questions':'false','--dataset_name':'d2l_gemma_pairs'}.items():
        assert argv[argv.index(flag)+1]==value
    assert '_d2l_pair_' in argv[argv.index('--exp_path')+1]


@pytest.mark.parametrize('objective',['ce','kl'])
def test_flat_pairs_retain_second_order_energy_training(objective):
    from transformers import GPT2Config
    from grad_memgpt import GradMemGPT,GradMemGPTConfig
    model=GradMemGPT(GradMemGPTConfig(base_config=GPT2Config(vocab_size=32,n_embd=8,n_layer=1,n_head=1,
        n_positions=32,pad_token_id=0,bos_token_id=1,eos_token_id=2),memory_backend='prefix',n_mem_tokens=2,
        K=1,K_sampling=False,lr=.4,grad_mode='second',write_objective='energy',freeze_backbone=True,
        attn_implementation='eager'))
    batch=D2LPairCollator(SimpleNamespace(pad_token_id=0),objective)([pair(5),pair(6)])
    loss=model(**batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    grads=[p.grad for n,p in model.named_parameters() if 'energy' in n and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum()>0 for g in grads)


def test_plain_release_pairs_use_native_validation_and_keep_long_qas(tmp_path):
    root=tmp_path/'raw/google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0/fw_qa_v2/train'
    root.mkdir(parents=True)
    def source_row(ctx, answer_length):
        ids=[1,4]+[5]*answer_length
        return {'ctx_ids':[1,ctx], 'input_ids':[ids], 'response_start_end':[[2,len(ids)]],
                'logprobs_vals':[[[-3.]*16]*answer_length],
                'logprobs_indices':[[list(range(16))]*answer_length]}
    training=[source_row(100+i,300 if i==0 else 1) for i in range(120)]
    pq.write_table(pa.Table.from_pylist(training),root/'train.parquet')
    pq.write_table(pa.Table.from_pylist([source_row(999,1)]),root/'part_val_0000.parquet')
    class Tokenizer:
        def decode(self, ids, **kwargs):return str(ids)
    output=tmp_path/'out'
    manifest=prepare(tmp_path/'raw',output,set(),Tokenizer(),eval_examples=1)
    ds=datasets.load_from_disk(str(output))
    assert len(ds['train'])==120  # no artificial 10% training-data discard
    assert len(ds['validation'])==1
    assert len(ds['train'][0]['input_ids'])==302  # only the context is capped
    assert manifest['max_read_tokens']==0
    assert manifest['validation_source']=='released'
    assert manifest['longest_train_pair_indices'][0]==0
