from types import SimpleNamespace
from pathlib import Path
import json
import os
import shlex
import subprocess
import pytest
from rouge_score.rouge_scorer import RougeScorer
from benchmark_eval import (build_passages, score_answer, d2l_bow_f1,
                            GenerationBenchmarkEvaluator, GenerationBenchmarkCallback)


def test_real_rouge_differs_from_d2l_word_order_invariant_f1():
    score=score_answer('dog bites man',['man bites dog'],RougeScorer(['rougeL'],use_stemmer=True))
    assert score['d2l_bow_f1']==1
    assert score['rouge_l_f1']==pytest.approx(1/3)
    assert score['exact_match']==0
    assert d2l_bow_f1('the red red fox','red fox')==pytest.approx(0.8)


def test_multireference_em_and_d2l_normalization():
    score=score_answer('THE cat',['dog','cat'],RougeScorer(['rougeL'],use_stemmer=True))
    assert score['exact_match']==1 and score['strict_exact_match']==0
    assert score['d2l_bow_f1']==1
    assert d2l_bow_f1('blue—green','blue green')==1
    assert d2l_bow_f1('', '')==0


@pytest.mark.parametrize('name', ['squad','drop','ropes'])
def test_full_set_keeps_long_contexts_and_all_questions(name):
    rows=[]
    for i in range(3):
        row={'id':str(i),'query_id':str(i),'question':'who?',
             'context':'long '*3000,'passage':'long '*3000,
             'background':'long '*1500,'situation':'long '*1500,
             'answers':{'text':['first','second']},'answers_spans':{'spans':['first','second']}}
        rows.append(row)
    passages=build_passages(rows,name)
    assert len(passages)==1
    assert len(passages[0]['qas'])==3
    assert passages[0]['qas'][0]['answers']['text']==['first','second']
    assert len(passages[0]['context'].split())==3000


def test_generation_schedule_is_independent_and_not_repeated(monkeypatch):
    import benchmark_eval
    monkeypatch.setattr(benchmark_eval,'load_benchmark_sets',lambda _: {})
    evaluator=GenerationBenchmarkEvaluator('unused',interval=7)
    calls=[]
    def run(trainer):
        calls.append(trainer.state.global_step)
        evaluator.last_step=trainer.state.global_step
        return {'generation':1}
    evaluator.run=run
    callback=GenerationBenchmarkCallback(evaluator)
    trainer=SimpleNamespace(state=SimpleNamespace(global_step=0),log=lambda _:None)
    callback.trainer=trainer
    control=SimpleNamespace(should_evaluate=False)
    for step in (0,1,7,7,8,14):
        trainer.state.global_step=step
        callback.on_step_end(None,trainer.state,control)
    assert calls==[7,14]
    assert control.should_evaluate is False


def test_launcher_propagates_generation_controls_without_changing_regular_eval():
    env={**os.environ,'DRY_RUN':'true','GENERATION_EVAL_STEPS':'5000',
         'GENERATION_EVAL_BATCH_SIZE':'3','GENERATION_EVAL_MAX_NEW_TOKENS':'128',
         'GENERATION_EVAL_DATA_ROOT':'/tmp/benchmarks','EVAL_STEPS':'250'}
    argv=shlex.split(subprocess.check_output(['bash','scripts/run_energygradmem_on_d2l.sh'],env=env,text=True).splitlines()[0])
    for name,value in {'--generation_eval_steps':'5000','--generation_eval_batch_size':'3',
        '--generation_eval_max_new_tokens':'128','--generation_eval_data_root':'/tmp/benchmarks',
        '--eval_steps':'250'}.items():assert argv[argv.index(name)+1]==value
    assert '_geneval5000_gb3_gn128' in argv[argv.index('--exp_path')+1]


def test_real_tiny_model_generation_writes_once_and_restores_mode(tmp_path,monkeypatch):
    import torch
    from transformers import GPT2Config
    from grad_memgpt import GradMemGPT,GradMemGPTConfig
    import benchmark_eval
    class Tokenizer:
        pad_token_id=0
        eos_token_id=2
        def get_vocab(self):return {'<end_of_turn>':2}
        def apply_chat_template(self,*args,**kwargs):return [1,3,4]
        def encode(self,*args,**kwargs):return [5]
        def convert_tokens_to_ids(self,*args):return 2
        def decode(self,ids,**kwargs):return ' '.join(map(str,ids))
    tokenizer=Tokenizer()
    model=GradMemGPT(GradMemGPTConfig(base_config=GPT2Config(vocab_size=16,n_embd=8,n_layer=1,n_head=1,
        n_positions=32,pad_token_id=0,bos_token_id=1,eos_token_id=2),memory_backend='prefix',n_mem_tokens=2,
        K=1,K_sampling=False,lr=.4,grad_mode='second',write_objective='energy',freeze_backbone=True,
        attn_implementation='eager')).train()
    passages=[{'id':'p','context':'secret','qas':[{'id':str(i),'question':'who?',
               'answers':{'text':['5']}} for i in range(3)]}]
    monkeypatch.setattr(benchmark_eval,'load_benchmark_sets',lambda _: {name:passages for name in ('squad','drop','ropes')})
    calls=[]
    model.register_forward_hook(lambda *args:calls.append(1))
    accelerator=SimpleNamespace(process_index=0,num_processes=1,device=torch.device('cpu'),
        mixed_precision='no',is_main_process=True,unwrap_model=lambda m:m,
        wait_for_everyone=lambda:None,reduce=lambda x,**kwargs:x)
    trainer=SimpleNamespace(accelerator=accelerator,model_wrapped=model,processing_class=tokenizer,
        state=SimpleNamespace(global_step=5000),args=SimpleNamespace(output_dir=str(tmp_path)))
    result=GenerationBenchmarkEvaluator('unused',batch_size=2,max_new_tokens=2).run(trainer)
    assert model.training and model.grad_mode=='second'
    assert len(calls)==3  # once per dataset/passage, not once per QA
    assert result['eval_generation_squad_questions']==3
    report=json.loads((tmp_path/'generation_eval/step-005000/aggregate.json').read_text())
    assert set(report['datasets'])=={'squad','drop','ropes'}
    for name in report['datasets']:
        assert len((tmp_path/f'generation_eval/step-005000/{name}.rank-0.jsonl').read_text().splitlines())==3

    # The next training WRITE must still retain its second-order gradient path.
    from d2l_data import D2LCollator
    batch=D2LCollator(tokenizer)([{'ctx_ids':[1,3,4], 'input_ids':[[1,3,4,5,2]],
        'response_start_end':[[3,5]]}])
    loss=model(**batch)['loss']
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_repeated_drop_ids_preserve_all_official_rows():
    rows=[{'query_id':'same','passage':'context','question':'who?',
           'answers_spans':{'spans':[answer]}} for answer in ['first','second']]
    result=build_passages(rows,'drop')
    assert len(result)==1 and len(result[0]['qas'])==2
    assert len({q['id'] for q in result[0]['qas']})==2
    assert all(q['source_id']=='same' for q in result[0]['qas'])
