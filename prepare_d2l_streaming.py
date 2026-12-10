"""Bounded-memory preparation of a diverse D2L subset for full training.

Writes Arrow incrementally. Context-hash split is passage-disjoint; evaluation
pools are capped independently of the size of the training corpus.
"""
import argparse
import hashlib
import gc
import warnings
import json
from pathlib import Path
import random
import shutil
import tempfile
import datasets
from datasets.arrow_writer import ArrowWriter
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare_d2l import context_key


def prepare(source, output, official_contexts, tokenizer, contexts=250000,
            max_context_tokens=256, max_read_tokens=256, max_questions=4,
            eval_passages=1024, seed=143, sources="fineweb"):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if contexts < 16 or eval_passages < 1 or max_questions < 1:
        raise ValueError('Invalid subset dimensions')
    def text_key(text):
        return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
    blocked = {text_key(text) for text in official_contexts}
    domains = {'fw_qa_v2'} if sources == 'fineweb' else {
        'fw_qa_v2', 'squad_compact', 'drop_compact', 'ropes_compact'}
    if sources not in ('fineweb', 'all'):
        raise ValueError('sources must be fineweb or all')
    def domain_of(path):
        return next((part for part in path.parts if part in domains), None)
    files = sorted(f for f in source.rglob('*.parquet')
                   if domain_of(f) and 'train' in f.parts and '_val_' not in f.name
                   and 'gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0' in f.parts)
    if not files:
        raise ValueError('No matching Gemma D2L training parquet shards')
    found = {domain_of(f) for f in files}
    if sources == 'all' and found != domains:
        raise ValueError(f'Missing D2L sources: {sorted(domains - found)}')
    rng = random.Random(seed)
    rng.shuffle(files)
    quota = (contexts+len(files)-1)//len(files)
    fields = ['input_ids', 'response_start_end', 'logprobs_vals', 'logprobs_indices']
    features = datasets.Features.from_arrow_schema(pq.ParquetFile(files[0]).schema_arrow)
    features = datasets.Features({k: features[k] for k in ['ctx_ids', *fields]})
    source_counts = dict.fromkeys(sorted(found), 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}.preparing-', dir=output.parent))
    names = ('train','validation','question_holdout')
    writers = {name:ArrowWriter(path=str(staging/f'{name}.arrow'), features=features,
                                writer_batch_size=32) for name in names}
    dataset = None
    counts = dict.fromkeys(names, 0)
    seen = set()
    selected_files = []
    try:
        with (staging/'selections.jsonl').open('w') as selections:
            # All-source mode refills short shards from remaining eligible rows.
            # Keep the original FineWeb-only traversal unchanged.
            traversal = [(path, quota) for path in files]
            if sources == 'all':
                traversal += [(path, contexts) for path in files]
            for path, file_quota in traversal:
                parquet = pq.ParquetFile(path)
                missing = set(['ctx_ids', *fields]) - set(parquet.schema_arrow.names)
                if missing:
                    raise ValueError(f'Missing columns {missing}: {path}')
                groups = list(range(parquet.num_row_groups))
                rng.shuffle(groups)
                kept = 0
                for group in groups:
                    table = parquet.read_row_group(group, columns=["ctx_ids", *fields])
                    order = list(range(table.num_rows))
                    rng.shuffle(order)
                    for index in order:
                        row = table.slice(index,1).to_pylist()[0]
                        ctx = row['ctx_ids']
                        if not ctx or isinstance(ctx[0],list) or len(ctx)>max_context_tokens:
                            continue
                        key = context_key(ctx)
                        if key in seen:
                            continue
                        decoded = tokenizer.decode(ctx, skip_special_tokens=False)
                        if '<start_of_turn>user' in decoded:
                            decoded = decoded.split('<start_of_turn>user',1)[1].split('<end_of_turn>',1)[0].strip()
                        if text_key(decoded) in blocked:
                            continue
                        n = len(row['input_ids'])
                        if any(len(row[field]) != n for field in fields):
                            raise ValueError(f'Mismatched QA columns: {path}')
                        eligible = [i for i in range(n) if 1 <= row['response_start_end'][i][0]
                                    < row['response_start_end'][i][1] <= len(row['input_ids'][i]) <= max_read_tokens]
                        if len(eligible)<2:
                            continue
                        rng.shuffle(eligible)
                        eligible = eligible[:max_questions+1]
                        row = {'ctx_ids':ctx, **{field:[row[field][i] for i in eligible] for field in fields}}
                        seen.add(key)
                        is_validation = int(key[:16],16)%10 == 0
                        if is_validation:
                            if counts['validation']<eval_passages:
                                writers['validation'].write(row)
                                counts['validation']+=1
                        else:
                            train = {'ctx_ids':ctx, **{field:row[field][:-1] for field in fields}}
                            writers['train'].write(train)
                            counts['train']+=1
                            if counts['question_holdout']<eval_passages:
                                writers['question_holdout'].write({'ctx_ids':ctx, **{field:[row[field][-1]] for field in fields}})
                                counts['question_holdout']+=1
                        selections.write(json.dumps({'file':str(path),'row_group':group,'row':index,
                                                     'context_sha256':key,'validation_context':is_validation})+'\n')
                        kept+=1
                        source_counts[domain_of(path)] += 1
                        if len(seen)%1000==0:
                            print('PREP_PROGRESS',len(seen),counts,flush=True)
                        if kept>=file_quota or len(seen)>=contexts:
                            break
                    if kept>=file_quota or len(seen)>=contexts:
                        break
                selected_files.append({'file':str(path),'bytes':path.stat().st_size,'selected_contexts':kept})
                if len(seen)>=contexts:
                    break
        if sources == 'all' and not all(source_counts.values()):
            raise ValueError(f'No eligible contexts from some sources: {source_counts}')
        if len(seen)!=contexts or not all(counts.values()):
            raise ValueError(f'Incomplete subset: {len(seen)}/{contexts}, splits={counts}')
        for writer in writers.values():
            writer.finalize()
        dataset = datasets.DatasetDict({name:datasets.Dataset.from_file(str(staging/f'{name}.arrow')) for name in names})
        dataset.save_to_disk(str(staging/'dataset'), max_shard_size='512MB')
        manifest = {'source':str(source.resolve()),'contexts_requested':contexts,'actual_contexts':len(seen),
                    'splits':counts,'seed':seed,'max_context_tokens':max_context_tokens,
                    'max_read_tokens':max_read_tokens,'max_questions':max_questions,
                    'eval_passages_cap':eval_passages,'selection':'seeded per-shard quota, random row groups and rows',
                    'passage_split':'SHA256(context tokens) first 64 bits mod 10 == 0 for validation',
                    'official_squad_exclusion':'exact whitespace-normalized decoded context SHA256',
                    'question_holdout_warning':'formulation holdout only; may paraphrase training facts',
                    'sources':sources, 'source_contexts':source_counts,
                    'source_files':selected_files}
        (staging/'dataset'/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        shutil.move(str(staging/'selections.jsonl'),str(staging/'dataset'/'selections.jsonl'))
        (staging/'dataset').rename(output)
        print('PREPARED',json.dumps({k:v for k,v in manifest.items() if k!='source_files'}),flush=True)
        return manifest
    finally:
        for writer in writers.values():
            stream = getattr(writer,'stream',None)
            if stream is not None and not stream.closed:
                stream.close()
        # Release Arrow memory maps before unlinking files on NFS. Cleanup
        # must not turn a successfully published dataset into a failed job.
        dataset = None
        gc.collect()
        try:
            shutil.rmtree(staging)
        except OSError as error:
            warnings.warn(f"Temporary staging cleanup deferred: {staging}: {error}", RuntimeWarning)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--official-squad',required=True,type=Path)
    p.add_argument('--contexts',type=int,default=250000)
    p.add_argument('--max-context-tokens',type=int,default=256)
    p.add_argument('--max-read-tokens',type=int,default=256)
    p.add_argument('--max-questions',type=int,default=4)
    p.add_argument('--eval-passages',type=int,default=1024)
    p.add_argument('--seed',type=int,default=143)
    p.add_argument('--sources',choices=('fineweb','all'),default='fineweb')
    args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained('google/gemma-2-2b-it')
    official=datasets.load_from_disk(str(args.official_squad))['validation']
    kwargs=vars(args).copy();kwargs.pop('official_squad')
    prepare(**kwargs,official_contexts=set(official['context']),tokenizer=tokenizer)


if __name__=='__main__':
    main()
