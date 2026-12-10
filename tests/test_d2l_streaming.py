from pathlib import Path
import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from prepare_d2l_streaming import prepare


def test_streamed_subset_is_disjoint_and_keeps_aligned_targets(tmp_path):
    source=tmp_path/'google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0/fw_qa_v2/train'
    source.mkdir(parents=True)
    rows=[]
    for i in range(120):
        rows.append({'ctx_ids':[1,100+i], 'input_ids':[[1,4,5],[1,6,7],[1,8,9]],
                     'response_start_end':[[2,3]]*3,
                     'logprobs_vals':[[[-3.]*16]]*3,
                     'logprobs_indices':[[list(range(16))]]*3})
    pq.write_table(pa.Table.from_pylist(rows),source/'part.parquet')
    class Tokenizer:
        def decode(self, ids, **kwargs): return f'context-{ids[-1]}'
    output=tmp_path/'output'
    manifest=prepare(tmp_path/'google',output,{'context-100'},Tokenizer(),contexts=64,
                     max_questions=2,eval_passages=4)
    ds=datasets.load_from_disk(str(output))
    train={tuple(row['ctx_ids']) for row in ds['train']}
    valid={tuple(row['ctx_ids']) for row in ds['validation']}
    heldout={tuple(row['ctx_ids']) for row in ds['question_holdout']}
    assert train.isdisjoint(valid) and heldout <= train
    assert (1,100) not in train|valid|heldout
    assert manifest['actual_contexts']==64
    assert len(ds['validation'])<=4 and len(ds['question_holdout'])<=4
    for row in ds['train']:
        assert len(row['input_ids'])==2
        for i,bounds in enumerate(row['response_start_end']):
            assert len(row['logprobs_vals'][i])==bounds[1]-bounds[0]
    assert len((output/'selections.jsonl').read_text().splitlines())==64
    assert not list(tmp_path.glob('.output.preparing-*'))


def test_published_dataset_survives_nfs_cleanup_failure(tmp_path, monkeypatch):
    import errno
    import pytest
    import prepare_d2l_streaming as module
    source=tmp_path/'google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0/fw_qa_v2/train'
    source.mkdir(parents=True)
    rows=[{'ctx_ids':[1,i+100], 'input_ids':[[1,4,5],[1,6,7]],
           'response_start_end':[[2,3]]*2,'logprobs_vals':[[[-3.]*16]]*2,
           'logprobs_indices':[[list(range(16))]]*2} for i in range(120)]
    pq.write_table(pa.Table.from_pylist(rows),source/'part.parquet')
    class Tokenizer:
        def decode(self, ids, **kwargs): return str(ids)
    def fail_cleanup(path):
        raise OSError(errno.ENOTEMPTY,'NFS pending unlink',str(path))
    monkeypatch.setattr(module.shutil,'rmtree',fail_cleanup)
    output=tmp_path/'published'
    with pytest.warns(RuntimeWarning,match='cleanup deferred'):
        manifest=prepare(tmp_path/'google',output,set(),Tokenizer(),contexts=64,eval_passages=4)
    assert manifest['actual_contexts']==64
    assert len(datasets.load_from_disk(str(output))['train'])>0
    assert (output/'split_manifest.json').exists()


def test_all_sources_include_each_domain_but_exclude_release_validation(tmp_path):
    root = tmp_path / 'google/gemma-2-2b-it_temp_0.0_closed_qa_prob_1.0'
    domains = ['fw_qa_v2', 'squad_compact', 'drop_compact', 'ropes_compact']
    for number, domain in enumerate(domains):
        path = root / domain / 'train'
        path.mkdir(parents=True)
        rows = [{'ctx_ids': [1, 1000 + number * 100 + i],
                 'input_ids': [[1, 4, 5], [1, 6, 7]],
                 'response_start_end': [[2, 3]] * 2,
                 'logprobs_vals': [[[-3.] * 16]] * 2,
                 'logprobs_indices': [[list(range(16))]] * 2,
                 'extra_metadata': domain} for i in range(40)]
        pq.write_table(pa.Table.from_pylist(rows), path / 'part.parquet')
        pq.write_table(pa.Table.from_pylist([dict(rows[0], ctx_ids=[1, 9999])]),
                       path / 'part_val_000.parquet')
    class Tokenizer:
        def decode(self, ids, **kwargs): return str(ids)
    output = tmp_path / 'all-output'
    m = prepare(tmp_path / 'google', output, set(), Tokenizer(),
                contexts=64, eval_passages=4, sources='all')
    assert set(m['source_contexts']) == set(domains)
    assert all(m['source_contexts'].values())
    assert sum(m['source_contexts'].values()) == 64
    ds = datasets.load_from_disk(str(output))
    assert all(row['ctx_ids'] != [1, 9999] for split in ds.values() for row in split)
    assert 'extra_metadata' not in ds['train'].column_names


def test_all_sources_refuse_missing_domains(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='No matching Gemma'):
        prepare(tmp_path, tmp_path / 'output', set(), None, contexts=64, sources='all')
