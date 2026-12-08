
# Train the bag-of-words logistic regression with mini-batch SGD

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from model import CLASS_NAMES, NewsClassifier, bucket_ids_to_counts, texts_to_bucket_ids
from preprocess import prepare_data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def take_items(items, idx):
    out = []
    for i in idx:
        out.append(items[i])
    return out


class UrlCountDataset(Dataset):
    # Produce the count vector only when the item is used,
    # so the full (N, 50000) matrix is not stored in memory

    def __init__(self, id_lists, labels):
        self.id_lists = id_lists
        self.labels = labels

    def __len__(self):
        return len(self.id_lists)

    def __getitem__(self, idx):
        counts = bucket_ids_to_counts([self.id_lists[idx]])[0]
        label = int(self.labels[idx])
        return counts, label


def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()
    total_loss = 0
    num_data = 0
    correct = 0

    for (x, y) in dataloader:
        forward = model(x)
        loss = criterion(forward, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        y_hat = forward.argmax(dim=1)
        correct += (y_hat == y).sum().item()
        num_data += y.shape[0]

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / num_data
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    num_data = 0
    correct = 0

    with torch.no_grad():
        for (x, y) in dataloader:
            forward = model(x)
            loss = criterion(forward, y)

            total_loss += loss.item()
            y_hat = forward.argmax(dim=1)
            correct += (y_hat == y).sum().item()
            num_data += y.shape[0]

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / num_data
    return avg_loss, accuracy


def make_optimizer(model, lr, weight_decay):
    # L2 (weight decay) only on the weights, not on the bias
    groups = [{"params": [model.linear.weight], "weight_decay": weight_decay},
              {"params": [model.linear.bias], "weight_decay": 0.0}]
    return torch.optim.SGD(groups, lr=lr)


def train_lr(model, train_ids, y_train, val_ids, y_val, lr, weight_decay,
             max_epochs, batch_size, save_path, patience=3):
    train_dataloader = DataLoader(UrlCountDataset(train_ids, y_train), batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(UrlCountDataset(val_ids, y_val), batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, lr, weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, train_dataloader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_dataloader, criterion)

        # early stopping: save the best model,
        # stop when val loss did not improve for 3 epochs
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # load the best model
    model.load_state_dict(torch.load(save_path))
    return best_epoch


def train_lr_fixed_epochs(model, all_ids, all_y, lr, weight_decay, epochs, batch_size):
    # Train the final model on all data, no validation
    train_dataloader = DataLoader(UrlCountDataset(all_ids, all_y), batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, lr, weight_decay)
    for epoch in range(epochs):
        train_one_epoch(model, train_dataloader, criterion, optimizer)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="../data/url_train.csv")
    p.add_argument("--extra-csv", default="../data/extra_train_newest.csv")
    p.add_argument("--output", default="./model.pt")
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)

    # Load url_train + extra_train
    texts = []
    labels = []
    sources = []
    for csv_path in [args.csv, args.extra_csv]:
        file_texts, file_labels = prepare_data(csv_path)
        for i in range(len(file_texts)):
            if file_labels[i] == "":      # not a Fox News or NBC link
                continue
            texts.append(file_texts[i])
            labels.append(file_labels[i])
            sources.append(os.path.basename(csv_path))

    # "FoxNews" : 0, "NBC" :  1
    y_list = []
    for name in labels:
        y_list.append(CLASS_NAMES.index(name))
    y_all = np.array(y_list)
    print("Total data:", len(texts))

    # 80/10/10 split, stratified by source + label
    g = []
    for i in range(len(texts)):
        g.append(sources[i] + "_" + labels[i])
    g = np.array(g)
    all_idx = np.arange(len(texts))

    # 20% val + test
    train_idx, rest_idx = train_test_split(all_idx, test_size=0.2, random_state=args.seed, stratify=g)

    # 10% val 10% test
    g_rest = g[rest_idx]
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=args.seed, stratify=g_rest)

    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    # hash each headline once
    train_ids = texts_to_bucket_ids(take_items(texts, train_idx))
    val_ids = texts_to_bucket_ids(take_items(texts, val_idx))
    test_ids = texts_to_bucket_ids(take_items(texts, test_idx))

    criterion = nn.CrossEntropyLoss()
    val_dataloader = DataLoader(UrlCountDataset(val_ids, y_val), batch_size=args.batch_size, shuffle=False)
    test_dataloader = DataLoader(UrlCountDataset(test_ids, y_test), batch_size=args.batch_size, shuffle=False)
    save_path = "./best_w.pt"

    # Choose learning rate and weight decay on the validation set
    lr_list = [0.1, 0.3, 1.0]
    wd_list = [0.0, 0.0001, 0.001, 0.01]
    best_acc = 0
    best_lr, best_wd, best_epoch, best_model = None, None, None, None
    for lr in lr_list:
        for wd in wd_list:
            # same seed for each setting
            set_seed(args.seed)
            model = NewsClassifier()
            epoch = train_lr(model, train_ids, y_train, val_ids, y_val, lr, wd,
                             args.max_epochs, args.batch_size, save_path)
            val_loss, val_acc = evaluate(model, val_dataloader, criterion)

            print(f"lr={lr} weight_decay={wd} best epoch={epoch} | val loss {val_loss:.4f} acc {val_acc:.4f}")

            if val_acc > best_acc:
                best_acc = val_acc
                best_lr, best_wd, best_epoch, best_model = lr, wd, epoch, model

    test_loss, test_acc = evaluate(best_model, test_dataloader, criterion)
    print(f"\nBest lr={best_lr} weight_decay={best_wd} epochs={best_epoch} | val acc {best_acc:.4f} | test acc {test_acc:.4f}")

    # Final model: retrain on all data with the best setting
    all_ids = texts_to_bucket_ids(texts)
    set_seed(args.seed)
    final_model = NewsClassifier()
    train_lr_fixed_epochs(final_model, all_ids, y_all, best_lr, best_wd, best_epoch, args.batch_size)

    os.remove(save_path)
    torch.save(final_model.state_dict(), args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
