# spam-guard

Labels an SMS message as spam or not spam, using TF-IDF features and logistic regression, trained on the SMS Spam Collection.

## Usage

Run these from `spam-guard/` with the project's virtual environment active. The raw dataset goes in `data/raw/SMSSpamCollection`.

```sh
make data                                  # clean the raw file and split it into train and test
make train                                 # fit on all of train.csv and save models/spam_model.joblib
make predict MESSAGE="WIN a free prize now"
make eval                                  # choose the threshold, using train.csv only
```

To compare all models with cross-validation, run `python -m spamguard.modeling.train`.

## Results

A message is spam when its probability is at least 0.216 (`THRESHOLD` in `spamguard/config.py`). The threshold was chosen on the training data so that at most 1% of real messages are flagged.

| Metric              | Cross-validation (train) |  Test |
| ------------------- | -----------------------: | ----: |
| Precision           |                    0.930 | 0.895 |
| Recall              |                    0.932 | 0.930 |
| F1                  |                    0.931 | 0.912 |
| False positive rate |                    0.010 | 0.016 |

Test precision and F1 are a few points below cross-validation. The false positive rate on test (1.6%) is above the 1% limit the threshold was chosen for.

The test split is for this final score only (`python -m spamguard.eval --final`). Do not change the model or the threshold based on it.
