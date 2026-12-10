import re
import string
from collections import Counter
from typing import List
import datasets
import torch


def answer_end_token_id(tokenizer):
    """Use Gemma's assistant turn boundary when available; otherwise EOS."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    return vocab.get("<end_of_turn>", tokenizer.eos_token_id)


def tokenize_answer_sequences(tokenizer, texts, add_eos=True, **kwargs):
    """Append a supervised answer boundary before padding (Gemma EOT, else EOS).

    Return a separate EOS mask: special-token offsets are (0, 0), so ordinary
    character-span label masking cannot identify the terminal token.
    """
    end_id = answer_end_token_id(tokenizer)
    if add_eos and end_id is None:
        raise ValueError("Answer training requires a tokenizer with an EOS token")
    encoded = tokenizer(texts, **kwargs)
    if not add_eos:
        encoded["eos_mask"] = torch.zeros_like(encoded["input_ids"], dtype=torch.bool)
        return encoded
    rows = []
    for i in range(len(texts)):
        active = encoded["attention_mask"][i].bool()
        ids = encoded["input_ids"][i, active]
        offsets = encoded["offset_mapping"][i, active]
        # Some tokenizers automatically append literal EOS. For Gemma this
        # must become the assistant turn boundary, not EOS followed by EOT.
        if ids.numel() and end_id != tokenizer.eos_token_id and ids[-1].item() == tokenizer.eos_token_id:
            ids, offsets = ids[:-1], offsets[:-1]
        if not ids.numel() or ids[-1].item() != end_id:
            ids = torch.cat((ids, ids.new_tensor([end_id])))
            offsets = torch.cat((offsets, offsets.new_zeros((1, 2))))
        rows.append((ids, offsets))
    width = max(len(ids) for ids, _ in rows)
    multiple = kwargs.get("pad_to_multiple_of") or 1
    width = ((width + multiple - 1) // multiple) * multiple
    ids = encoded["input_ids"].new_full((len(rows), width), tokenizer.pad_token_id)
    mask = torch.zeros_like(ids)
    offsets = encoded["offset_mapping"].new_zeros((len(rows), width, 2))
    eos_mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (row_ids, row_offsets) in enumerate(rows):
        start = width - len(row_ids) if tokenizer.padding_side == "left" else 0
        end = start + len(row_ids)
        ids[i, start:end] = row_ids
        offsets[i, start:end] = row_offsets
        mask[i, start:end] = 1
        eos_mask[i, end - 1] = True
    return {"input_ids": ids, "attention_mask": mask,
            "offset_mapping": offsets, "eos_mask": eos_mask}

# code for metrics is taken from
# https://github.com/deeppavlov/DeepPavlov/blob/5f9fbed0c7191466bc7621e604b810f66f254c03/deeppavlov/metrics/squad_metrics.py


def squad_v1_exact_match(y_true: List[List[str]], y_predicted: List[str]) -> float:
    """ Calculates Exact Match score between y_true and y_predicted
        EM score uses the best matching y_true answer:
            if y_pred equal at least to one answer in y_true then EM = 1, else EM = 0
        Skips examples without an answer.
    Args:
        y_true: list of correct answers (correct answers are represented by list of strings)
        y_predicted: list of predicted answers
    Returns:
        exact match score : float
    """
    EM_total = 0
    count = 0
    for ground_truth, prediction in zip(y_true, y_predicted):
        if len(ground_truth[0]) == 0:
            # skip empty answers
            continue
        count += 1
        EMs = [int(normalize_answer(gt) == normalize_answer(prediction)) for gt in ground_truth]
        EM_total += max(EMs)
    return 100 * EM_total / count if count > 0 else 0


def squad_v1_f1(y_true: List[List[str]], y_predicted: List[str]) -> float:
    """ Calculates F-1 score between y_true and y_predicted
        F-1 score uses the best matching y_true answer

        Skips examples without an answer.
    Args:
        y_true: list of correct answers (correct answers are represented by list of strings)
        y_predicted: list of predicted answers
    Returns:
        F-1 score : float
    """
    f1_total = 0.0
    count = 0
    for ground_truth, prediction in zip(y_true, y_predicted):
        if len(ground_truth[0]) == 0:
            # skip empty answers
            continue
        count += 1
        prediction_tokens = normalize_answer(prediction).split()
        f1s = []
        for gt in ground_truth:
            gt_tokens = normalize_answer(gt).split()
            common = Counter(prediction_tokens) & Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1s.append(0.0)
                continue
            precision = 1.0 * num_same / len(prediction_tokens)
            recall = 1.0 * num_same / len(gt_tokens)
            f1 = (2 * precision * recall) / (precision + recall)
            f1s.append(f1)
        f1_total += max(f1s)
    return 100 * f1_total / count if count > 0 else 0


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def preprocess_train_fn(example):
    context = example['context'].strip() + ' '
    question = example['question'].strip() + ' '
    answer = example['answers']['text'][0].strip()
    return {'context': context, 'query': question, 'target': answer}


# def preprocess_valid_fn(example):
#     context = example['context'].strip() + ' '
#     question = example['question'].strip() + ' '
#     # keep all answers for final metrics with generate method
#     answers = [text.strip() for text in example['answers']['text']]
#     return {'context': context, 'query': question, 'target': answers}

def preprocess_dataset(raw_dataset):
    return datasets.DatasetDict({
        'train': raw_dataset['train'].map(preprocess_train_fn, remove_columns=raw_dataset['train'].column_names),
        'valid': raw_dataset['validation'].map(preprocess_train_fn,
                                               remove_columns=raw_dataset['validation'].column_names)
        })
