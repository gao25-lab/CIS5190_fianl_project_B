from __future__ import annotations

import math
import re
import zlib
from typing import List

import torch
import torch.nn as nn

# index 0 = FoxNews, index 1 = NBC
CLASS_NAMES = ["FoxNews", "NBC"]

# Number of hash buckets 
# increase to 2^21 for larger dataset
NUM_BUCKETS = 2 ** 21

# Character n-gram sizes taken inside each word
CHAR_NGRAMS = (2, 3, 4, 5)

# Word n-gram is 2


def _words(text: str) -> List[str]:
    # Lowercase and keep only letters
    lower_text = text.lower()
    return re.findall(r"[a-z]+", lower_text)


def _hash_tokenize(feature: str) -> int:
    # Stable hash 
    # Used a faster hash, return integer directly
    # change for faster training
    feature_bytes = feature.encode("utf-8")
    hash_val = zlib.crc32(feature_bytes)
    return hash_val % NUM_BUCKETS


def text_to_features(text: str) -> dict:
    """
    Headline -> {bucket id: count}.

    Features: word unigrams, word bigrams and character n-grams (2-5)
    - Count 
    """
    words = _words(text)
    feats = {}

    # Get a hash val
    # add a count by 1
    def add(f):
        j = _hash_tokenize(f)
        feats[j] = feats.get(j, 0) + 1

    # unigram
    for w in words:
        add("w:" + w)

    # bigram
    for a, b in zip(words, words[1:]):
        add("b:" + a + "_" + b)

    # Character n-grams inside each word
    # longer the words, the more character n gram features
    for w in words:
        padded = " " + w + " "
        for n in CHAR_NGRAMS:
            num_piece = len(padded) - n + 1
            for i in range(num_piece):
                piece = padded[i:i + n]
                add("c:" + piece)
    return feats


class NewsClassifier(nn.Module):
    """
    Logistic regression on hashed TF-IDF features (words + bigrams + char n-grams).
    """

    def __init__(self):
        super().__init__()
        # Two weights for fox and NBC each
        self.linear = nn.Linear(NUM_BUCKETS, 2)
        # IDF value of every bucket, learned from the training data
        # Used for TF-IDF need to save as with pt
        self.register_buffer("idf", torch.ones(NUM_BUCKETS))

    def texts_to_sparse(self, texts) -> torch.Tensor:
        # Build a sparse TF-IDF matrix, each row L2-normalized
        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            feats = text_to_features(t)

            # if empty skip the title
            if not feats:
                continue

            # Record keys
            ids = list(feats.keys())

            # (1+log(appearance)) * idf table
            tfidf_list = []
            for j in ids:
                count = feats[j]
                tf_val = 1.0 + math.log(count)
                idf_val = float(self.idf[j])
                tfidf_list.append(tf_val * idf_val)

            # length of this row: sqrt of the sum of squares
            sum_square = 0.0
            for x in tfidf_list:
                sum_square += x * x
            norm = math.sqrt(sum_square)
            if norm == 0:
                norm = 1.0

            for j, x in zip(ids, tfidf_list):
                # row number = which title
                rows.append(i)

                # hash bucket number for each feature
                cols.append(j)

                # store normalize value
                vals.append(x / norm)

        # pack the r,c,v and build sparse matrix
        idx = torch.tensor([rows, cols], dtype=torch.long)
        val_tensor = torch.tensor(vals, dtype=torch.float32)
        matrix_size = (len(texts), NUM_BUCKETS)
        return torch.sparse_coo_tensor(idx, val_tensor, matrix_size)

    def forward(self, x_sparse):
        # spares matrix * weight + bias
        weight_t = self.linear.weight.t()
        scores = torch.sparse.mm(x_sparse, weight_t)
        return scores + self.linear.bias

    @torch.no_grad()
    def predict(self, texts):
        self.eval()
        texts = list(texts)
        x_sparse = self.texts_to_sparse(texts)
        logits = self.forward(x_sparse)

        # index of the larger score in each row 0 or 1
        pred_list = logits.argmax(dim=1).tolist()

        # 0 "FoxNews", 1 "NBC"
        name_list = []
        for k in pred_list:
            name_list.append(CLASS_NAMES[k])
        return name_list


def get_model():
    return NewsClassifier()
