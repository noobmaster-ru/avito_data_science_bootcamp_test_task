"""Оценка границ кандидатов энкодером E5 из первого задания (опционально)."""

import json
import random
from itertools import groupby

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer

from features import ordered_spans

CATEGORY = {"Goods": "товары", "Transport": "транспорт", "Services": "услуги", "Realty": "недвижимость"}
WINDOW = 64
BATCH_SIZE = 64
FROZEN = 8


def windows(rows, tokenizer):
    """Каждый кандидат попадает ровно в одно окно своей реплики покупателя."""
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    categories = {key: ids(text) for key, text in CATEGORY.items()}
    cursor = 0
    for row in rows:
        msgs = json.loads(row["payload"])
        spans = ordered_spans(msgs)
        for i, group in groupby(spans, key=lambda s: s.index):
            prev = ids(msgs[i - 1]["text"][-80:])[-9:] if i else []
            after = ids(msgs[i + 1]["text"][:80])[:9] if i + 1 < len(msgs) else []
            prefix = [cls] + categories[row["vertical"]] + [sep] + prev + [sep]
            encoded = tokenizer(msgs[i]["text"], add_special_tokens=False,
                                return_offsets_mapping=True, verbose=False)
            tokens, offsets = encoded.input_ids, encoded.offset_mapping
            groups = {}
            for span in group:
                overlap = [j for j, (a, b) in enumerate(offsets) if a < span.end and b > span.start]
                if not overlap:
                    raise ValueError("Не удалось сопоставить сумму с токенами")
                start, end = overlap[0], overlap[-1]
                # Короткие сообщения разделяют одно окно. В длинных сохраняем контекст с двух сторон.
                left = max(0, min((start + end - WINDOW) // 2, len(tokens) - WINDOW))
                right = min(len(tokens), max(left + WINDOW, end + 1))
                shift = len(prefix) - left
                groups.setdefault((left, right), []).append((cursor, shift + start, shift + end))
                cursor += 1
            for (left, right), spans_in_window in groups.items():
                yield prefix + tokens[left:right] + [sep] + after + [sep], spans_in_window


@torch.no_grad()
def cache_batches(model, tokenizer, samples):
    """Нижние слои заморожены. Храним их выходы в памяти только на время эксперимента."""
    batches = []
    samples.sort(key=lambda pair: len(pair[0]))
    model.eval()
    for pos in range(0, len(samples), BATCH_SIZE):
        chunk = samples[pos:pos + BATCH_SIZE]
        ids = pad_sequence([torch.tensor(seq) for seq, _ in chunk], batch_first=True,
                           padding_value=tokenizer.pad_token_id)
        mask = model.get_extended_attention_mask(ids.ne(tokenizer.pad_token_id), ids.shape)
        hidden = model.embeddings(input_ids=ids)
        for layer in model.encoder.layer[:FROZEN]:
            hidden = layer(hidden, attention_mask=mask)[0]
        indices = [(idx, k, start, end) for k, (_, spans) in enumerate(chunk)
                   for idx, start, end in spans]
        batches.append((hidden.half(), mask, torch.tensor(indices).T))
    return batches


class SpanScorer(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.layers = encoder.encoder.layer[FROZEN:]
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(encoder.config.hidden_size, 2))

    def forward(self, hidden, mask, indices):
        hidden = hidden.float()
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask)[0]
        scores = self.head(hidden)
        _, row, start, end = indices
        return scores[row, start, 0] + scores[row, end, 1]


def neural_scores(data, train_ids, model_path, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True)
    if encoder.config.model_type != "bert" or len(encoder.encoder.layer) != 12:
        raise ValueError("Нужен 12-слойный BERT из первого задания")
    is_train = np.isin(data.chat, train_ids)
    train, other = [], []
    for sample in windows(data.rows, tokenizer):
        first_candidate = sample[1][0][0]
        if is_train[first_candidate]:
            train.append(sample)
        else:
            other.append(sample)
    print(f"Окна для обучения и оценки E5: {len(train)}, {len(other)}", flush=True)
    train_batches = cache_batches(encoder, tokenizer, train)
    eval_batches = cache_batches(encoder, tokenizer, other)
    print("Выходы восьми замороженных слоёв готовы", flush=True)
    scorer = SpanScorer(encoder)
    del encoder, train, other
    optimizer = torch.optim.AdamW([
        {"params": scorer.layers.parameters(), "lr": 4e-5},
        {"params": scorer.head.parameters(), "lr": 7e-4},
    ])
    labels = torch.tensor(data.y, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(3):
        rng.shuffle(train_batches)
        scorer.train()
        losses = []
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(scorer(*batch), labels[batch[2][0]])
            loss.backward()
            nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(f"E5 эпоха {epoch + 1}, BCE {np.mean(losses):.4f}", flush=True)

    scores = np.full(len(data.chat), np.nan)
    scorer.eval()
    with torch.inference_mode():
        for batch in eval_batches:
            scores[batch[2][0].numpy()] = scorer(*batch).sigmoid().numpy()
    if not np.all(np.isfinite(scores[~is_train])):
        raise ValueError("Пропущены кандидаты при оценке")
    return scores
