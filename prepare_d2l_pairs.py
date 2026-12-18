"""Stream released Gemma D2L QA groups into independent context/query pairs.

No QA pool, per-context QA cap, held-out-question pool, or fixed QA selection.
Every length-eligible released QA becomes its own training example. The default
uses the released validation shards and every eligible training-shard row.
"""
import argparse
import gc
import hashlib
import heapq
import json
from pathlib import Path
import random
import shutil
import tempfile
import warnings

import datasets
from datasets.arrow_writer import ArrowWriter
import pyarrow.parquet as pq
from prepare_d2l import context_key

DOMAINS = {'fw_qa_v2', 'squad_compact', 'drop_compact', 'ropes_compact', 'pwc_compact'}
BASE_TAGS = ('gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0',
             'gemma-2-2b-it_temp_0.0_closed_qa_prob_0.0')
FIELDS = ('input_ids', 'response_start_end', 'logprobs_vals', 'logprobs_indices')


def prepare(source, output, official_contexts, tokenizer, max_context_tokens=256,
            max_read_tokens=0, eval_examples=1024, seed=143, validation_source="released"):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if min(max_context_tokens, eval_examples) < 1 or max_read_tokens < 0:
        raise ValueError('Length limits and validation size must be positive')
    def text_key(text):
        return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
    blocked = {text_key(text) for text in official_contexts}
    all_files = sorted(p for p in source.rglob('*.parquet') if
        any(tag in p.parts for tag in BASE_TAGS) and
        DOMAINS.intersection(p.parts) and 'train' in p.parts)
    files = [p for p in all_files if '_val_' not in p.name]
    val_files = [p for p in all_files if '_val_' in p.name]
    if validation_source not in ('released','hash'):
        raise ValueError('validation_source must be released or hash')
    if validation_source=='released' and not val_files:
        raise ValueError('Released validation shards are required; download all Gemma D2L directories')
    if not files:
        raise ValueError('No Gemma D2L training parquet shards')
    # Preserve plain source ordering; the training DataLoader shuffles pairs.
    original = datasets.Features.from_arrow_schema(pq.ParquetFile(files[0]).schema_arrow)
    features = datasets.Features({'ctx_ids':original['ctx_ids'],
        **{field:original[field].feature for field in FIELDS}})
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}.preparing-', dir=output.parent))
    writers = {name:ArrowWriter(path=str(staging/f'{name}.arrow'), features=features,
        writer_batch_size=32) for name in ('train','validation')}
    counts = dict.fromkeys(writers, 0)
    source_pairs = {name:0 for name in sorted(DOMAINS)}
    context_rows = 0
    validation_context_keys = set()
    longest = []
    max_read_observed = 0
    dataset = None
    try:
        if validation_source=='released':
            for path in val_files:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=['ctx_ids', *FIELDS]):
                    for row in batch.to_pylist():
                        ctx = row['ctx_ids']
                        if not ctx or len(ctx)>max_context_tokens:
                            continue
                        decoded = tokenizer.decode(ctx, skip_special_tokens=False)
                        if '<start_of_turn>user' in decoded:
                            decoded = decoded.split('<start_of_turn>user',1)[1].split('<end_of_turn>',1)[0].strip()
                        if text_key(decoded) in blocked:
                            continue
                        for i, ids in enumerate(row['input_ids']):
                            a,b=row['response_start_end'][i]
                            if not 1<=a<b<=len(ids):raise ValueError(f'Invalid response bounds: {path}')
                            if max_read_tokens and len(ids)>max_read_tokens:continue
                            writers['validation'].write({'ctx_ids':ctx, **{f:row[f][i] for f in FIELDS}})
                            validation_context_keys.add(context_key(ctx))
                            counts['validation']+=1
                            if counts['validation']>=eval_examples:break
                        if counts['validation']>=eval_examples:break
                    if counts['validation']>=eval_examples:break
                if counts['validation']>=eval_examples:break
        for path in files:
            domain = next(part for part in path.parts if part in DOMAINS)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=['ctx_ids', *FIELDS]):
                for row in batch.to_pylist():
                    ctx = row['ctx_ids']
                    if not ctx or isinstance(ctx[0],list) or len(ctx)>max_context_tokens:
                        continue
                    decoded = tokenizer.decode(ctx, skip_special_tokens=False)
                    if '<start_of_turn>user' in decoded:
                        decoded = decoded.split('<start_of_turn>user',1)[1].split('<end_of_turn>',1)[0].strip()
                    if text_key(decoded) in blocked:
                        continue
                    n = len(row['input_ids'])
                    if any(len(row[field]) != n for field in FIELDS):
                        raise ValueError(f'Misaligned QA columns: {path}')
                    if validation_source=='released' and context_key(ctx) in validation_context_keys:
                        continue
                    split = ('validation' if int(context_key(ctx)[:16],16)%10==0 else 'train') if validation_source=='hash' else 'train'
                    context_rows += 1
                    # Preserve every QA. Repeated contexts are separate examples,
                    # including when they occur in different released source rows.
                    for i in range(n):
                        ids = row['input_ids'][i]
                        bounds = row['response_start_end'][i]
                        if not 1 <= bounds[0] < bounds[1] <= len(ids):
                            raise ValueError(f'Invalid response bounds: {path}')
                        if max_read_tokens and len(ids)>max_read_tokens:continue
                        if split == 'validation' and counts[split]>=eval_examples:
                            continue
                        pair = {'ctx_ids':ctx, **{field:row[field][i] for field in FIELDS}}
                        writers[split].write(pair)
                        counts[split] += 1
                        if split=='train':
                            source_pairs[domain] += 1
                            max_read_observed=max(max_read_observed,len(ids))
                            candidate=(len(ids),counts['train']-1)
                            if len(longest)<128:heapq.heappush(longest,candidate)
                            elif candidate>longest[0]:heapq.heapreplace(longest,candidate)
                    if context_rows%10000==0:
                        print('PAIR_PREP_PROGRESS',context_rows,counts,flush=True)
        if not all(counts.values()):
            raise ValueError(f'Empty pair split: {counts}')
        for writer in writers.values():writer.finalize()
        dataset = datasets.DatasetDict({name:datasets.Dataset.from_file(str(staging/f'{name}.arrow')) for name in writers})
        dataset.save_to_disk(str(staging/'dataset'), max_shard_size='512MB')
        manifest = {'source':str(source.resolve()),'training_unit':'context_query_pair',
            'dataset_format':'d2l_pair','splits':counts,'train_pairs_by_source':source_pairs,
            'eligible_source_context_rows':context_rows,'max_context_tokens':max_context_tokens,
            'max_read_tokens':max_read_tokens,'eval_examples_cap':eval_examples,'seed':seed,
            'qa_pool':None,'qa_cap_per_context':None,'question_holdout':False,
            'context_subset_limit':None,'selection':'all length-eligible released QAs from training shards',
            'validation_source':validation_source,
            'split':('released validation shards; training excludes selected validation contexts' if validation_source=='released'
                     else 'SHA256(context tokens) first 64 bits mod 10 == 0 for validation; capped validation only'),
            'max_read_tokens_observed':max_read_observed,
            'longest_train_pair_indices':[index for length,index in sorted(longest,reverse=True)],
            'official_squad_exclusion':'exact whitespace-normalized decoded context SHA256'}
        (staging/'dataset/split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (staging/'dataset').rename(output)
        print('PREPARED_PAIRS',json.dumps(manifest),flush=True)
        return manifest
    finally:
        for writer in writers.values():
            stream = getattr(writer,'stream',None)
            if stream is not None and not stream.closed:stream.close()
        dataset = None
        gc.collect()
        try:shutil.rmtree(staging)
        except OSError as error:warnings.warn(f'Temporary staging cleanup deferred: {error}',RuntimeWarning)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--official-squad',required=True,type=Path)
    parser.add_argument('--max-context-tokens',type=int,default=256)
    parser.add_argument('--max-read-tokens',type=int,default=0,help='0 preserves all released QA lengths')
    parser.add_argument('--validation-source',choices=('released','hash'),default='released')
    parser.add_argument('--eval-examples',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=143)
    args=parser.parse_args()
    from transformers import AutoTokenizer
    official=datasets.load_from_disk(str(args.official_squad))['validation']
    kwargs=vars(args).copy();kwargs.pop('official_squad')
    prepare(**kwargs,official_contexts=set(official['context']),
            tokenizer=AutoTokenizer.from_pretrained('google/gemma-2-2b-it'))


if __name__=='__main__':main()
