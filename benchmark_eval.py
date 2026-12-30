"""Full official validation-set generation, on a separate optimizer-step schedule.

EM is SQuAD-normalized exact string match (strict string EM is also reported).
ROUGE-L F1 uses the actual longest common subsequence with stemming. d2l_bow_f1
reproduces SakanaAI/doc-to-lora's normalized multiset word F1, best reference.
DROP uses the released HF answer-span strings as reference candidates, matching
D2L's reference policy; these are text metrics, not DROP's native span-set scorer.
No context-length filtering, truncation or example subsampling is performed.
"""
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import string
import time

import torch
from squad_utils import normalize_answer, answer_end_token_id

DATASETS = ('squad', 'drop', 'ropes')
METRICS = ('exact_match', 'strict_exact_match', 'rouge_l_f1', 'd2l_bow_f1',
           'avg_generation_tokens', 'avg_generation_words')


def normalize_d2l(text):
    # Match humanize_str + normalize_answer in the released D2L eval_utils.py.
    text = re.sub(r'[\u00AD\u180E\u200B-\u200F\u202A-\u202E\u2060\u2066-\u2069\uFEFF]', '', text)
    text = re.sub(r'[ \t\x0B\f]+$', '', text, flags=re.MULTILINE)
    for chars, replacement in [('\u00a0', ' '), ('—–', '-'), ('“”«»„', '"'), ('‘’ʼ', "'"), ('…', '...')]:
        text = re.sub('[' + re.escape(chars) + ']', replacement, text)
    text = ' '.join(re.split('[' + re.escape(string.punctuation) + ']', text.lower()))
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def d2l_bow_f1(prediction, reference):
    pred, ref = normalize_d2l(prediction).split(), normalize_d2l(reference).split()
    overlap = sum((Counter(pred) & Counter(ref)).values())
    return 2 * overlap / (len(pred) + len(ref)) if overlap else 0.


def score_answer(prediction, references, scorer):
    refs = list(dict.fromkeys(ref.strip() for ref in references if ref.strip()))
    if not refs:
        raise ValueError('A benchmark QA needs at least one labeled reference')
    return {
        'exact_match': float(any(normalize_answer(prediction) == normalize_answer(ref) for ref in refs)),
        'strict_exact_match': float(any(prediction.strip() == ref for ref in refs)),
        'rouge_l_f1': max(scorer.score(ref, prediction)['rougeL'].fmeasure for ref in refs),
        'd2l_bow_f1': max(d2l_bow_f1(prediction, ref) for ref in refs),
    }


def build_passages(rows, name):
    """Keep every QA and group it by exact context. No token-length cap."""
    if name not in DATASETS:
        raise ValueError(name)
    grouped, seen = {}, set()
    for index, row in enumerate(rows):
        if name == 'squad':
            context, refs = row['context'], row['answers']['text']
        elif name == 'drop':
            context, refs = row['passage'], row['answers_spans']['spans']
        else:
            context = row['background'] + '\n' + row['situation']
            refs = row['answers']['text']
        source_id = str(row.get('id', row.get('query_id', index)))
        # HF DROP includes repeated query IDs. Preserve every official row,
        # with an unambiguous internal ID rather than dropping annotations.
        qid = f'{source_id}::row-{index}'
        seen.add(qid)
        if not context.strip() or not refs or not any(ref.strip() for ref in refs):
            raise ValueError(f'Unlabeled/empty {name} validation row: {qid}')
        passage = grouped.setdefault(context, {'id':hashlib.sha256(context.encode()).hexdigest(),
                                                'context':context, 'qas':[]})
        passage['qas'].append({'id':qid, 'source_id':source_id, 'question':row['question'], 'answers':{'text':list(refs)}})
    if not grouped:
        raise ValueError(f'Empty {name} validation set')
    return list(grouped.values())


def load_benchmark_sets(data_root):
    from datasets import load_from_disk
    out = {}
    for name in DATASETS:
        dataset = load_from_disk(str(Path(data_root) / name))
        out[name] = build_passages(dataset['validation'], name)
    return out


def generate_passage(model, tokenizer, passage, device, question_batch_size, max_new_tokens, mixed_precision):
    """WRITE once, then generate all questions in bounded READ batches."""
    from d2l_data import D2LSquadCollator
    from squad_ext import PassageQACollator, build_left_padded_prefix
    gemma = '<end_of_turn>' in tokenizer.get_vocab()
    collator = D2LSquadCollator(tokenizer) if gemma else PassageQACollator(tokenizer)
    def move(batch):
        return {k:move(v) for k,v in batch.items()} if isinstance(batch,dict) else batch.to(device)
    def autocast():
        if device.type == 'cuda' and mixed_precision in ('bf16', 'fp16'):
            return torch.autocast('cuda', dtype=torch.bfloat16 if mixed_precision == 'bf16' else torch.float16)
        return nullcontext()
    # A single QA READ materializes the written memory without expanding all
    # reference QAs into a full-vocabulary logits tensor at once.
    first = move(collator([{**passage, 'qas':passage['qas'][:1]}]))
    with torch.no_grad(), autocast():
        output = model(input_ids=first['input_ids'], labels=None, return_mem=True)
    memory, context = output['memory_state'], first['input_ids']['context_input_ids']
    del output, first
    stop_ids = list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None})

    # Sort questions by length to minimize left-padding waste, then restore original order.
    indexed_qas = list(enumerate(passage['qas']))
    indexed_qas.sort(key=lambda item: len(item[1]['question']))
    results = [None] * len(indexed_qas)
    idx = 0
    cur_bs = max(1, int(question_batch_size))
    while idx < len(indexed_qas):
        chunk = indexed_qas[idx:idx + cur_bs]
        questions = [qa for _, qa in chunk]
        batch = move(collator([{**passage, 'qas':questions}]))
        prefix, mask = build_left_padded_prefix(batch['input_ids']['query_input_ids'], batch['labels'], tokenizer.pad_token_id)
        try:
            with torch.no_grad(), autocast():
                answers = model.greedy_generate_answers(memory, context, prefix, mask,
                    query_passage_indices=batch['input_ids']['query_passage_indices'],
                    max_new_tokens=max_new_tokens, stop_token_ids=stop_ids)
        except torch.OutOfMemoryError:
            del batch, prefix, mask
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            continue
        for (orig_i, qa), tokens in zip(chunk, answers.tolist()):
            answer = []
            for token in tokens:
                if token == tokenizer.pad_token_id or token in stop_ids:
                    break
                answer.append(token)
            results[orig_i] = (qa, tokenizer.decode(answer, skip_special_tokens=True).strip(), len(answer))
        idx += len(chunk)
    for item in results:
        yield item


def generate_passages_batched(model, tokenizer, passages, device, question_batch_size, max_new_tokens, mixed_precision, passage_batch_size=8):
    """Multi-passage batched WRITE + length-sorted batched READ with automatic OOM backoff."""
    from d2l_data import D2LSquadCollator
    from squad_ext import PassageQACollator, build_left_padded_prefix
    gemma = '<end_of_turn>' in tokenizer.get_vocab()
    collator = D2LSquadCollator(tokenizer) if gemma else PassageQACollator(tokenizer)
    def move(batch):
        return {k:move(v) for k,v in batch.items()} if isinstance(batch,dict) else batch.to(device)
    def autocast():
        if device.type == 'cuda' and mixed_precision in ('bf16', 'fp16'):
            return torch.autocast('cuda', dtype=torch.bfloat16 if mixed_precision == 'bf16' else torch.float16)
        return nullcontext()

    stop_ids = list({tokenizer.eos_token_id, answer_end_token_id(tokenizer)} - {None})
    # Sort passages by context length to minimize WRITE padding waste
    sorted_passages = sorted(passages, key=lambda p: len(p['context']))
    p_idx = 0
    cur_p_bs = max(1, int(passage_batch_size))
    max_q_bs = max(1, int(question_batch_size))

    while p_idx < len(sorted_passages):
        p_batch = sorted_passages[p_idx:p_idx + cur_p_bs]
        try:
            first = move(collator([{**p, 'qas':p['qas'][:1]} for p in p_batch]))
            with torch.no_grad(), autocast():
                output = model(input_ids=first['input_ids'], labels=None, return_mem=True)
            memory, context = output['memory_state'], first['input_ids']['context_input_ids']
            del output, first
        except torch.OutOfMemoryError:
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            if cur_p_bs == 1:
                raise
            cur_p_bs = max(1, cur_p_bs // 2)
            continue

        flat_qas = [(pi, p, qa) for pi, p in enumerate(p_batch) for qa in p['qas']]
        flat_qas.sort(key=lambda item: len(item[2]['question']))
        q_idx = 0
        cur_q_bs = max_q_bs
        while q_idx < len(flat_qas):
            chunk = flat_qas[q_idx:q_idx + cur_q_bs]
            sub_batch = move(collator([{**p, 'qas':[qa]} for _, p, qa in chunk]))
            q_pidx = torch.tensor([pi for pi, _, _ in chunk], dtype=torch.long, device=device)
            prefix, mask = build_left_padded_prefix(sub_batch['input_ids']['query_input_ids'], sub_batch['labels'], tokenizer.pad_token_id)
            try:
                with torch.no_grad(), autocast():
                    answers = model.greedy_generate_answers(memory, context, prefix, mask,
                        query_passage_indices=q_pidx,
                        max_new_tokens=max_new_tokens, stop_token_ids=stop_ids)
            except torch.OutOfMemoryError:
                del sub_batch, q_pidx, prefix, mask
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                if cur_q_bs == 1:
                    raise
                cur_q_bs = max(1, cur_q_bs // 2)
                continue
            for (_, p, qa), tokens in zip(chunk, answers.tolist()):
                answer = []
                for token in tokens:
                    if token == tokenizer.pad_token_id or token in stop_ids:
                        break
                    answer.append(token)
                yield p, qa, tokenizer.decode(answer, skip_special_tokens=True).strip(), len(answer)
            q_idx += len(chunk)
        p_idx += len(p_batch)


class GenerationBenchmarkEvaluator:
    def __init__(self, data_root, interval=5000, batch_size=4, max_new_tokens=256):
        if interval < 1 or batch_size < 1 or max_new_tokens < 1:
            raise ValueError('Generation eval interval, batch size and token cap must be positive')
        from rouge_score.rouge_scorer import RougeScorer
        self.scorer = RougeScorer(['rougeL'], use_stemmer=True)
        self.sets = load_benchmark_sets(data_root)
        self.interval, self.batch_size, self.max_new_tokens = interval, batch_size, max_new_tokens
        self.last_step = None

    def due(self, step):
        return step > 0 and step % self.interval == 0 and step != self.last_step

    def run(self, trainer):
        scorer = self.scorer
        accelerator = trainer.accelerator
        model = accelerator.unwrap_model(trainer.model_wrapped)
        was_training, grad_mode = model.training, model.grad_mode
        rank, world = accelerator.process_index, accelerator.num_processes
        step = trainer.state.global_step
        output = Path(trainer.args.output_dir) / 'generation_eval' / f'step-{step:06d}'
        output.mkdir(parents=True, exist_ok=True)
        metrics, report = {}, {'step':step, 'datasets':{}, 'protocol':{
            'split':'full validation', 'context_cap':None, 'question_batch_size':self.batch_size,
            'max_new_tokens':self.max_new_tokens, 'decoding':'greedy; stop at EOS/end-of-turn',
            'em':'SQuAD-normalized best-reference exact string match; strict string EM also reported',
            'rouge_l_f1':'actual LCS ROUGE-L F1, Porter stemming, best reference',
            'd2l_bow_f1':'D2L normalization and multiset word F1, best reference',
            'drop_reference_policy':'HF answers_spans.spans as candidates, matching D2L; not native DROP span-set scoring',
            'length':'answer tokens excluding stop/padding; whitespace-separated words also reported'}}
        model.eval(); model.grad_mode = 'none'
        try:
            for name, passages in self.sets.items():
                accelerator.wait_for_everyone()
                started = time.perf_counter()
                sums = [0.] * (len(METRICS)+1)
                with (output/f'{name}.rank-{rank}.jsonl').open('w') as stream:
                    for passage, qa, generated, length in generate_passages_batched(
                        model, trainer.processing_class, passages[rank::world],
                        accelerator.device, max(self.batch_size, 64), self.max_new_tokens,
                        accelerator.mixed_precision, passage_batch_size=8,
                    ):
                        scores = score_answer(generated, qa['answers']['text'], scorer)
                        scores.update(avg_generation_tokens=length, avg_generation_words=len(generated.split()))
                        for i,key in enumerate(METRICS):sums[i] += scores[key]
                        sums[-1] += 1
                        stream.write(json.dumps({'id':qa['id'], 'source_id':qa.get('source_id',qa['id']), 'passage_id':passage['id'],
                            'question':qa['question'], 'references':qa['answers']['text'],
                            'generated':generated, **scores})+'\n')
                totals = accelerator.reduce(torch.tensor(sums, device=accelerator.device, dtype=torch.float64), reduction='sum').tolist()
                expected = sum(len(p['qas']) for p in passages)
                if int(totals[-1]) != expected:
                    raise RuntimeError(f'{name}: evaluated {totals[-1]} of {expected} questions')
                result = {key:totals[i]/expected for i,key in enumerate(METRICS)}
                result.update(questions=expected, passages=len(passages), runtime_seconds=time.perf_counter()-started)
                report['datasets'][name] = result
                metrics.update({f'eval_generation_{name}_{key}':value for key,value in result.items()})
                if accelerator.is_main_process:
                    (output/f'{name}.json').write_text(json.dumps(result, indent=2)+'\n')
                    print('GENERATION_BENCHMARK', step, name, json.dumps(result), flush=True)
            if accelerator.is_main_process:
                (output/'aggregate.json').write_text(json.dumps(report,indent=2)+'\n')
            self.last_step = step
        finally:
            model.grad_mode = grad_mode
            model.train(was_training)
        return metrics


from transformers import TrainerCallback


class GenerationBenchmarkCallback(TrainerCallback):
    """Independent of Trainer's regular eval_steps and checkpoint selection."""
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.trainer = None

    def on_step_end(self, args, state, control, **kwargs):
        if self.evaluator.due(state.global_step):
            metrics = self.evaluator.run(self.trainer)
            self.trainer.log(metrics)
        return control
