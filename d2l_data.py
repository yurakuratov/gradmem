"""D2L's pretokenized grouped QA and released top-16 distillation targets.

The KL option matches upstream's unnormalized top-16 soft cross entropy:
full-vocabulary student normalization, no teacher top-k renormalization.
Teacher entropy is constant and omitted, as in D2L's trainer.
"""
import torch


class D2LCollator:
    def __init__(self, tokenizer, objective='ce', max_questions=0):
        if objective not in ('ce', 'kl'):
            raise ValueError('objective must be ce or kl')
        self.pad = tokenizer.pad_token_id
        self.objective = objective
        self.max_questions = max_questions

    def __call__(self, passages):
        contexts, queries, targets, owners, vals, indices = [], [], [], [], [], []
        for owner, row in enumerate(passages):
            ctx = row['ctx_ids']
            if not ctx or isinstance(ctx[0], list):
                raise ValueError('Expected one nonempty flat context token sequence')
            contexts.append(torch.tensor(ctx, dtype=torch.long))
            n = len(row['input_ids'])
            if not n or len(row['response_start_end']) != n:
                raise ValueError('Missing or mismatched grouped QA boundaries')
            for i in range(min(n, self.max_questions) if self.max_questions else n):
                ids = row['input_ids'][i]
                start, end = row['response_start_end'][i]
                if not 1 <= start < end <= len(ids):
                    raise ValueError('Invalid response [start,end) bounds')
                # Preserve the released prompt and response tokens exactly. No
                # retokenization or added EOS: logits refer to these tokens.
                query = torch.tensor(ids[:end], dtype=torch.long)
                labels = torch.full_like(query, -100)
                labels[start:end] = query[start:end]
                queries.append(query)
                targets.append(labels)
                owners.append(owner)
                if self.objective == 'kl':
                    v = torch.tensor(row['logprobs_vals'][i], dtype=torch.float32)
                    ix = torch.tensor(row['logprobs_indices'][i], dtype=torch.long)
                    if v.shape != (end-start, 16) or ix.shape != v.shape:
                        raise ValueError('Teacher targets must have shape [response tokens,16]')
                    if not torch.isfinite(v).all() or (v > 0).any() or (ix < 0).any():
                        raise ValueError('Invalid teacher log probabilities or token IDs')
                    if any(len(set(token_ids)) != 16 for token_ids in ix.tolist()):
                        raise ValueError('Duplicate teacher top-16 token IDs')
                    vals.append(v)
                    indices.append(ix)
        pad = torch.nn.utils.rnn.pad_sequence
        grouped = {
            'context_input_ids': pad(contexts, batch_first=True, padding_value=self.pad),
            'query_input_ids': pad(queries, batch_first=True, padding_value=self.pad),
            'query_passage_indices': torch.tensor(owners, dtype=torch.long),
        }
        if vals:
            grouped['read_teacher'] = {'logprobs': torch.cat(vals), 'indices': torch.cat(indices)}
        return {'input_ids': grouped, 'labels': pad(targets, batch_first=True, padding_value=-100)}



class D2LPairCollator:
    """One flat context/query/answer row = one independent fast-memory state.

    Also passes through already-grouped rows (e.g., from D2LPackedDataset) so
    packed training and unpacked flat validation share a single collator.
    """
    def __init__(self, tokenizer, objective='ce'):
        self.grouped = D2LCollator(tokenizer, objective)

    def __call__(self, pairs):
        rows = []
        for pair in pairs:
            if not pair['input_ids']:
                raise ValueError('Empty input_ids in D2L pair row')
            if isinstance(pair['input_ids'][0], list):
                rows.append(pair)
            else:
                rows.append({'ctx_ids': pair['ctx_ids'], **{field: [pair[field]] for field in
                    ('input_ids', 'response_start_end', 'logprobs_vals', 'logprobs_indices') if field in pair}})
        return self.grouped(rows)


class D2LPackedDataset(torch.utils.data.Dataset):
    """Deterministically pack flat D2L pair contexts up to `pack_context_tokens`.

    Each item concatenates consecutive flat contexts (deduplicating adjacent
    identical contexts and inserting `sep_token_id` between distinct contexts)
    until adding the next context would exceed `pack_context_tokens`, and
    attaches up to `max_queries` corresponding QAs to that single packed context.
    """
    def __init__(self, base_dataset, pack_context_tokens: int, sep_token_id=None, max_queries: int = 24, stride: int = 16, mix_d2l: bool = False):
        if pack_context_tokens <= 0:
            raise ValueError('pack_context_tokens must be positive')
        self.base = base_dataset
        self.pack_context_tokens = int(pack_context_tokens)
        self.sep_token_id = sep_token_id
        self.max_queries = int(max_queries)
        self.stride = max(1, int(stride))
        self.mix_d2l = bool(mix_d2l)
        self._n = len(base_dataset)
        self._length = max(1, self._n // self.stride)

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        import random
        start = (idx * self.stride) % self._n
        target_passages = None
        if self.mix_d2l:
            rng = random.Random(f'd2l_mix:{idx}')
            u = rng.random()
            if u < 0.50:
                target_passages = 1
            elif u < 0.625:
                target_passages = 2
            else:
                target_passages = rng.randint(3, 16)

        packed_ctx = []
        last_ctx = None
        n_distinct = 0
        input_ids, rse, vals, indices = [], [], [], []
        has_kl = False

        cursor = start
        steps = 0
        max_scan = min(self._n, max(64, self.stride * 4))
        while steps < max_scan:
            row = self.base[cursor]
            cursor = (cursor + 1) % self._n
            steps += 1
            ctx = list(row['ctx_ids'])
            if not ctx:
                continue
            same_as_last = (last_ctx is not None and ctx == last_ctx)
            if not same_as_last:
                if target_passages is not None and n_distinct >= target_passages:
                    break
                sep = [self.sep_token_id] if (packed_ctx and self.sep_token_id is not None) else []
                if packed_ctx and len(packed_ctx) + len(sep) + len(ctx) > self.pack_context_tokens:
                    break
                if not packed_ctx and len(ctx) > self.pack_context_tokens:
                    ctx = ctx[:self.pack_context_tokens]
                packed_ctx.extend(sep)
                packed_ctx.extend(ctx)
                last_ctx = ctx
                n_distinct += 1

            input_ids.append(row['input_ids'])
            rse.append(row['response_start_end'])
            if 'logprobs_vals' in row and 'logprobs_indices' in row:
                has_kl = True
                vals.append(row['logprobs_vals'])
                indices.append(row['logprobs_indices'])

        if self.max_queries and len(input_ids) > self.max_queries:
            import random
            selected = sorted(random.Random(f'd2l_pack:{idx}').sample(range(len(input_ids)), self.max_queries))
            input_ids = [input_ids[i] for i in selected]
            rse = [rse[i] for i in selected]
            if has_kl:
                vals = [vals[i] for i in selected]
                indices = [indices[i] for i in selected]

        item = {
            'ctx_ids': packed_ctx,
            'input_ids': input_ids,
            'response_start_end': rse,
        }
        if has_kl:
            item['logprobs_vals'] = vals
            item['logprobs_indices'] = indices
        return item

def top16_token_losses(target_logits, valid, teacher):
    """Return losses only at response positions, in flattened question order."""
    logits = target_logits[valid].float()
    logp, indices = teacher['logprobs'], teacher['indices']
    if logp.shape != indices.shape or logp.shape != (logits.shape[0], 16):
        raise ValueError('Teacher targets do not align with masked causal response tokens')
    if (indices >= logits.shape[-1]).any():
        raise ValueError('Teacher token ID exceeds student vocabulary')
    selected_logq = logits.gather(-1, indices) - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -(logp.exp() * selected_logq).sum(-1)


def limit_d2l_questions(dataset, maximum, seed):
    """Fixed QA subset per training context, keeping all aligned teacher fields."""
    import random
    if not maximum:
        return dataset
    def select(row, index):
        n = len(row['input_ids'])
        selected = sorted(random.Random(f'{seed}:{index}').sample(range(n), min(n, maximum)))
        return {field: [row[field][i] for i in selected] for field in
                ('input_ids', 'response_start_end', 'logprobs_vals', 'logprobs_indices')}
    return dataset.map(select, with_indices=True, desc='Capping D2L training QAs')


class D2LSquadCollator:
    """Official SQuAD READ prompts using D2L's custom Gemma chat convention.

    Template: SakanaAI/doc-to-lora, MIT, chat_templates/google/gemma-2-2b-it.jinja.
    Instruction: their EVAL_INTX_TEMPLATES['squad']. No context enters READ.
    """
    def __init__(self, tokenizer):
        from pathlib import Path
        self.tokenizer = tokenizer
        template = Path(__file__).parent / 'templates/d2l_gemma_2_2b_it.jinja'
        self.template = template.read_text().replace('    ', '').replace('\n', '')

    def encode(self, text):
        return self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': ''}, {'role': 'user', 'content': text.strip()}],
            chat_template=self.template, tokenize=True, add_generation_prompt=True,
            return_attention_mask=False,
        )

    def __call__(self, passages):
        rows = []
        for passage in passages:
            row = {'ctx_ids': self.encode(passage['context']), 'input_ids': [], 'response_start_end': []}
            for qa in passage['qas']:
                prompt = ('Answer the following question. Output only the answer and do not output any other words.'
                          '\n\nQuestion: ' + qa['question'].strip())
                prefix = self.encode(prompt)
                answer = self.tokenizer.encode(qa['answers']['text'][0].strip(), add_special_tokens=False)
                answer += [self.tokenizer.convert_tokens_to_ids('<end_of_turn>')]
                row['input_ids'].append(prefix + answer)
                row['response_start_end'].append([len(prefix), len(prefix)+len(answer)])
            rows.append(row)
        return D2LCollator(self.tokenizer, 'ce')(rows)


def fast_lora_l1(memory_state):
    """D2L-style factor penalty, averaged over passages and memory slots.

    Penalize the final written A/B factors, not the static WRITE-only adapter.
    For each slot: mean(abs(A)) + mean(abs(B)); then average slots.
    """
    factors = memory_state.get('lora_mem', {})
    if not factors:
        raise ValueError('Generated-LoRA L1 requires nonempty LoRA fast memory')
    return torch.stack([a.float().abs().mean()+b.float().abs().mean()
                        for a,b in factors.values()]).mean()
