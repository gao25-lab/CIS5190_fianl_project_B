#Train the logistic regression (words + bigrams + char n-grams).

#Use sklearn for logistic regression with L2 regularization.
#Its solver runs until it converges, so we only need to choose C

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from model import CLASS_NAMES, NUM_BUCKETS, NewsClassifier, text_to_features
from preprocess import prepare_data


def load(csv_path, source):
    # Use our own preprocess.py, the same file the leaderboard uses,
    # to get the headline text and the label of every link
    texts, names = prepare_data(csv_path)
    rows = []
    for text, name in zip(texts, names):
        if name == "":      # not a Fox News or NBC link
            continue
        # "FoxNews"  0, "NBC" 1
        rows.append({"text": text, "y": CLASS_NAMES.index(name), "source": source})
    return pd.DataFrame(rows)


def to_counts(texts):
    # Raw count matrix (N, NUM_BUCKETS)
    r, c, v = [], [], []
    for i, t in enumerate(texts):

        # key item pair
        feats = text_to_features(t)
        for j, cnt in feats.items():
            r.append(i)
            c.append(j)
            v.append(cnt)
    # csr used for sklearn
    matrix_size = (len(texts), NUM_BUCKETS)
    return csr_matrix((v, (r, c)), shape=matrix_size, dtype=np.float64)


def fit_idf(counts):
    n = counts.shape[0]

    # Count number of apperance for each hash bucket
    df = np.bincount(counts.indices, minlength=NUM_BUCKETS)

    # apply idf calculation
    # produce idf table used in model
    ratio = (1 + n) / (1 + df)
    idf = np.log(ratio) + 1.0
    return idf


def tfidf(counts, idf):
    x = counts.copy()

    # preform similiar calculation in model
    x.data = 1.0 + np.log(x.data)
    x = x.multiply(idf).tocsr()

    # get length norm
    square = x.multiply(x)
    row_sum = square.sum(axis=1)
    row_sum = np.asarray(row_sum).ravel()
    norms = np.sqrt(row_sum)
    norms[norms == 0] = 1.0

    # apply norm
    scale = 1.0 / norms[:, None]
    x_norm = x.multiply(scale)
    return csr_matrix(x_norm)

# C = 1/λ
def train_lr(df, C, url_weight):
    # produce hash bucket count for each headline
    title_list = df.text.tolist()
    counts = to_counts(title_list)

    # produce idf table, form current data
    idf = fit_idf(counts)

    # adjust the url_train weight
    # which we find useful for smaller dataset
    w = np.where(df.source == "url_train", url_weight, 1.0)

    # Adjustment made for significantly much dataset
    # liblinear: made for many sparse features. The default solver (lbfgs)
    # stopped too early on 500k links (train acc only 0.83)
    clf = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=5000)
    tfidf_val = tfidf(counts, idf)
    label_list = df.y.values
    clf.fit(tfidf_val, label_list, sample_weight=w)
    return clf, idf


def accuracy(clf, idf, df):
    title_list = df.text.tolist();
    counts = to_counts(title_list);
    tfidf_val = tfidf(counts, idf);

    # 0 / 1 for each title
    pred_list = clf.predict(tfidf_val)
    # True / False for each title 
    correct = (pred_list == df.y.values)
    # fraction of True      
    return float(correct.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="../data/url_train.csv")
    p.add_argument("--extra-csv", default="../data/extra_train_full_2020_2026.csv")
    p.add_argument("--url-weight", type=float, default=1.0)
    p.add_argument("--output", default="./model.pt")
    p.add_argument("--seed", type=int, default=42)

    # use this C directly instead of choosing it on the validation set
    p.add_argument("--C", type=float, default=None)
    args = p.parse_args()

    url_df = load(args.csv, "url_train")
    extra_df = load(args.extra_csv, "extra_train")
    df = pd.concat([url_df, extra_df], ignore_index=True)

    print("Total data:", len(df))

    # 80/10/10 split, stratified by source + label
    g = df.source + "_" + df.y.astype(str)

    # 20% val + test
    tr, rest = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=g)

    # 10% val 10% test
    g_rest = g.loc[rest.index]
    val, test = train_test_split(rest, test_size=0.5, random_state=args.seed, stratify=g_rest)

    # Choose C on the validation set
    best_c, best_acc = None, -1
    if args.C:
        C_list = [args.C]
    else:
        C_list = [1, 4, 16, 64]
    for C in C_list:
        clf, idf = train_lr(tr, C, args.url_weight)
        acc = accuracy(clf, idf, val)
        train_acc = accuracy(clf, idf, tr)

        print(f"C={C} val acc {acc:.4f} | train acc {train_acc:.4f}")

        if acc > best_acc:
            best_c, best_acc = C, acc

    clf, idf = train_lr(tr, best_c, args.url_weight)
    test_acc = accuracy(clf, idf, test)
    print(f"\nBest C={best_c} | test acc {test_acc:.4f}")

    # Test the difference between our and class data
    for data in ["url_train", "extra_train"]:
        test_data = test[test.source == data]
        data_acc = accuracy(clf, idf, test_data)
        print(f"  test acc on {data} links: {data_acc:.4f}")

    # Final model: retrain on ALL labelled links 
    clf, idf = train_lr(df, best_c, args.url_weight)

    # accuracy on the links the model was trained on 
    # how well it remembers the train
    final_acc = accuracy(clf, idf, df)
    print(f"Final model train acc {final_acc:.4f}")

    
    model = NewsClassifier()

    # Convert from sklearn to pytorch
    with torch.no_grad():
        model.linear.weight.zero_()
        
        # sklearn only learns one row of weights for two classes:
        # positive score means NBC, negative means Fox.
        # learns the difference between two class, and remeber the difference
        nbc_weight = torch.tensor(clf.coef_[0], dtype=torch.float32)
        model.linear.weight[1] = nbc_weight
        nbc_bias = clf.intercept_[0]
        model.linear.bias[:] = torch.tensor([0.0, nbc_bias])
        idf_tensor = torch.tensor(idf, dtype=torch.float32)
        model.idf.copy_(idf_tensor)
    torch.save(model.state_dict(), args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
