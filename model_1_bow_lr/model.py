from __future__ import annotations

import hashlib
import re
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# 0 = FoxNews, 1 = NBC
CLASS_NAMES = ["FoxNews", "NBC"]
# Number of hash buckets
NUM_BUCKETS = 50000


def _simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    # replace punctuation with space, keep letters and numbers
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def _hash_token(token: str, mod: int) -> int:
    # stable hashing into [0, mod)
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h, 16) % mod


def texts_to_bucket_ids(texts, num_buckets=NUM_BUCKETS):
    # get the hash bucket number for each word in the headline
    id_lists = []
    for text in texts:
        ids = []
        for tok in _simple_tokenize(text):
            ids.append(_hash_token(tok, num_buckets))
        id_lists.append(ids)
    return id_lists


def bucket_ids_to_counts(id_lists, num_buckets=NUM_BUCKETS):
    # count number of appearance for each hash bucket (BoW)
    counts = torch.zeros(len(id_lists), num_buckets)

    for i in range(len(id_lists)):
        for j in id_lists[i]:
            counts[i, j] += 1
    return counts


def texts_to_counts(texts, num_buckets=NUM_BUCKETS):
    id_lists = texts_to_bucket_ids(texts, num_buckets)
    return bucket_ids_to_counts(id_lists, num_buckets)


class NewsClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.num_buckets = NUM_BUCKETS

        # Logistic regression: one linear layer with 2 outputs
        self.linear = nn.Linear(NUM_BUCKETS, 2)

    def forward(self, counts):
        return self.linear(counts)

    def lr_probs(self, counts):
        # convert scores to probability
        return F.softmax(self.forward(counts), dim=1)

    @torch.no_grad()
    def predict(self, texts):
        self.eval()
        texts_list = list(texts)
        counts = texts_to_counts(texts_list, self.num_buckets)
        probs = self.lr_probs(counts)
        pred_ids = torch.argmax(probs, dim=1).tolist()

        # 0 / 1 "FoxNews" / "NBC"
        preds = []
        for k in pred_ids:
            preds.append(CLASS_NAMES[k])
        return preds


def get_model():
    return NewsClassifier()
