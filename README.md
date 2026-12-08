# CIS 5190 Project B: News Source Classification

## Files

```
data/                              the provided links and the links we scraped
    url_train.csv                      provided by the course
    extra_train_newest.csv             M1
    extra_train_2022_2026.csv          M2
    extra_train_2025_all.csv           M3, M4, M5
    extra_train_full_2020_2026.csv     M6 (final model)
    extra_train_full_2018_2026.csv     M7

scrapers/
    scrape_full_2020_2026.py           collects the article links

model_1_bow_lr/                    bag-of-words logistic regression
    model.py, preprocess.py, train.py
    M1_newest_links.pt

model_2_tfidf_lr/                  TF-IDF + n-gram logistic regression
    model.py, preprocess.py, train.py
    M2_2022_2026.pt
    M3_2025_weight1.pt
    M4_2025_weight3.pt
    M5_2025_weight6.pt

model_3_tfidf_lr_full/             TF-IDF + n-gram logistic regression for the full dataset
    model.py, preprocess.py, train.py
    M6_final_2020_2026.pt              our final model
    M7_2018_2026.pt
    sample_pred.ipynb                  predicts the links in sample_data.csv
    sample_data.csv
    plot_code.ipynb                    makes the figures of the report
```

The name of each weight file starts with the model number of the report.
Every model is trained on `url_train.csv` together with one scraped file.

## Train the models

Run the commands inside the model folder. The new weights are saved as `model.pt`.

M1:

```
python train.py --extra-csv ../data/extra_train_newest.csv
```

M2 to M5:

```
python train.py --extra-csv ../data/extra_train_2022_2026.csv
python train.py --extra-csv ../data/extra_train_2025_all.csv
python train.py --extra-csv ../data/extra_train_2025_all.csv --url-weight 3
python train.py --extra-csv ../data/extra_train_2025_all.csv --url-weight 6
```

M6 and M7:

```
python train.py --C 64 --extra-csv ../data/extra_train_full_2020_2026.csv
python train.py --C 64 --extra-csv ../data/extra_train_full_2018_2026.csv
```
