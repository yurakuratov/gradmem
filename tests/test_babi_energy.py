import torch

from run_gradmemgpt_on_squad import collate_fn


class Tokenized(dict):
    __getattr__ = dict.__getitem__


class Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        if kwargs.get('return_offsets_mapping'):
            return Tokenized(input_ids=torch.tensor([[1, 2]]),
                             offset_mapping=torch.tensor([[[0, 2], [2, 4]]]))
        return Tokenized(input_ids=torch.tensor([[3, 4]]))


def test_babi_collator_keeps_context_separate_and_masks_query():
    tokenizer = Tokenizer()
    batch = collate_fn([{'context': 'story', 'query': 'q ', 'target': 'yes'}],
                       tokenizer, max_context_length=1016)
    assert tokenizer.calls[0][0] == ['story']
    assert tokenizer.calls[0][1]['max_length'] == 1016
    assert tokenizer.calls[0][1]['truncation'] is True
    assert tokenizer.calls[1][0] == ['q yes']
    assert batch['labels'].tolist() == [[-100, 2]]
    assert batch['input_ids']['context_input_ids'].tolist() == [[3, 4]]
