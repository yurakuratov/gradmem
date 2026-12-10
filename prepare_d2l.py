"""Prepare a deterministic grouped FineWeb D2L pilot, excluding official SQuAD.

Select contexts across all FineWeb shards, never split a passage across train
and validation. This pilot samples an equal number of shuffled rows per shard;
it is not a uniform sample of all corpus rows. Original token/logit fields stay
unchanged except for a deterministic shuffled QA pool and held-out questions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import datasets
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def context_key(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids)).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--official-squad', required=True, type=Path)
    p.add_argument('--contexts', type=int, default=4096)
    p.add_argument('--max-context-tokens', type=int, default=512)
    p.add_argument('--max-read-tokens', type=int, default=512)
    p.add_argument('--max-questions', type=int, default=4)
    p.add_argument('--seed', type=int, default=143)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.contexts < 16 or args.max_questions < 1:
        raise ValueError('Need >=16 contexts and >=1 question')
    tokenizer = AutoTokenizer.from_pretrained('google/gemma-2-2b-it')
    official = datasets.load_from_disk(str(args.official_squad))['validation']
    official_contexts = set(official['context'])
    def text_key(text):
        return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
    blocked = {text_key(text) for text in official_contexts}
    files = sorted(args.source.rglob('*.parquet'))
    # Deliberately use only diverse FineWeb QA, keeping benchmark mixtures out.
    files = [f for f in files if 'fw_qa' in str(f) and '_val_' not in f.name and 'gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0' in str(f)]
    if not files:
        raise ValueError(f'No Gemma FineWeb D2L shards under {args.source}')
    rng = random.Random(args.seed)
    rng.shuffle(files)
    quota = (args.contexts + len(files)-1)//len(files)
    rows, seen, selections = [], set(), []
    fields = ['input_ids', 'response_start_end', 'logprobs_vals', 'logprobs_indices']
    for path in files:
        parquet = pq.ParquetFile(path)
        # Randomize row-group order without materializing the entire corpus.
        groups = list(range(parquet.num_row_groups))
        rng.shuffle(groups)
        kept = 0
        for group in groups:
            table = parquet.read_row_group(group)
            order = list(range(table.num_rows))
            rng.shuffle(order)
            for index in order:
                row = table.slice(index, 1).to_pylist()[0]
                ctx = row['ctx_ids']
                if not ctx or isinstance(ctx[0], list) or len(ctx) > args.max_context_tokens:
                    continue
                key = context_key(ctx)
                decoded = tokenizer.decode(ctx, skip_special_tokens=False)
                if '<start_of_turn>user' in decoded:
                    decoded = decoded.split('<start_of_turn>user', 1)[1].split('<end_of_turn>', 1)[0].strip()
                if key in seen or text_key(decoded) in blocked:
                    continue
                n = len(row['input_ids'])
                if any(len(row[field]) != n for field in fields):
                    raise ValueError(f'Mismatched QA columns in {path}')
                eligible = [i for i in range(n) if 1 <= row['response_start_end'][i][0]
                            < row['response_start_end'][i][1] <= len(row['input_ids'][i]) <= args.max_read_tokens]
                if len(eligible) < 2:
                    continue
                rng.shuffle(eligible)
                eligible = eligible[:args.max_questions+1]
                row = {'ctx_ids': ctx, **{field: [row[field][i] for i in eligible] for field in fields}}
                rows.append(row)
                seen.add(key)
                selections.append({'path': str(path), 'row_group': group, 'row': index, 'context_sha256': key})
                kept += 1
                if kept >= quota or len(rows) >= args.contexts:
                    break
            if kept >= quota or len(rows) >= args.contexts:
                break
        if len(rows) >= args.contexts:
            break
    if len(rows) < 16:
        raise ValueError(f'Only {len(rows)} eligible contexts')
    rng.shuffle(rows)
    n_eval = max(1, len(rows)//10)
    validation, training = rows[:n_eval], rows[n_eval:]
    holdout = []
    for row in training:
        holdout.append({'ctx_ids': row['ctx_ids'], **{field: [row[field][-1]] for field in fields}})
        for field in fields:
            row[field] = row[field][:-1]
    dataset = datasets.DatasetDict({name: datasets.Dataset.from_list(split) for name, split in
                                   [('train', training), ('validation', validation), ('question_holdout', holdout)]})
    dataset.save_to_disk(str(args.output))
    manifest = {**{k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                'selection': 'seeded random row groups and rows; equal quota per FineWeb shard',
                'actual_contexts': len(rows), 'splits': {k: len(v) for k,v in dataset.items()},
                'official_squad_exclusion': 'exact whitespace-normalized decoded context SHA256',
                'question_holdout_warning': 'formulation holdout only; may paraphrase training facts',
                'source_files': [{'path': str(f), 'bytes': f.stat().st_size} for f in files],
                'selections': selections}
    (args.output/'split_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('selections', 'source_files')}, indent=2))


if __name__ == '__main__':
    main()
