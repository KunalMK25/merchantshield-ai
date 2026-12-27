# Results on public datasets

The daily system learns from simulated payments. To see how the method behaves on other data, it was also trained and
tested on four public datasets. **IEEE-CIS is the only one of them with real transactions**; Sparkov, TabFormer and
PaySim are simulated by their authors. None of the data is in this repository.

| Dataset | Data | Best model, on later unseen data | What it shows |
|---|---|---|---|
| IEEE-CIS | 590,540 real online card payments, 3.5% fraud | LightGBM: ROC-AUC 0.771, recall 79.8%, precision 6.3% | The method carries over in part, with many false alarms |
| Sparkov | 1,852,394 simulated card payments, 0.52% fraud | XGBoost: ROC-AUC 0.989, PR-AUC 0.596 | Strong ranking; precision is still only 10 to 13% |
| TabFormer | 1,234,472 simulated card payments (300 customers sampled), 0.12% fraud | XGBoost: ROC-AUC 0.761, PR-AUC 0.006 | Weak: the features leave out the payment channel, where most of the signal is |
| PaySim | 300,000 sampled mobile-money transfers | Too noisy to rate | Accounts appear only once, so there is no customer history to learn from |

## IEEE-CIS (real transactions)

Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection), provided by Vesta. The competition
rules do not allow the data to be passed on, so you download it yourself.

**Split by time.** Train on the earliest days, choose the threshold on the next ones, and score the last 118,108
payments (days 140 to 182) once.

**Features.** The 15 behaviour features, computed per card, plus `card_product_share`: how much of a card's earlier
spending was in the same product group. Two of the 15 carry nothing here, because the dataset has no usable device
identity and no record of failed payments. Location and account age are only rough stand-ins.

| Test | Threshold | ROC-AUC | Precision | Recall | False alarms |
|---|---|---|---|---|---|
| Original model, not retrained | 0.40 | 0.443 | 2.6% | 0.5% | 705 |
| Retrained, 15 features | 0.35 | 0.753 | 5.7% | 80.4% | 54,079 |
| **Retrained, with `card_product_share`** | **0.35** | **0.771** | **6.3%** | **79.8%** | **48,139** |

| Final model | Predicted honest | Predicted fraud |
|---|---|---|
| Really honest | 65,905 | 48,139 |
| Really fraud | 821 | 3,243 |

- A model trained on simulated payments **does not work on real ones without retraining**: its ranking came out worse
  than chance (0.443).
- After retraining it catches four frauds in five, but 42% of honest payments are flagged too. That is too many for
  real use.

To repeat it:

```bash
export IEEE_DATA_DIR=/path/to/the/csv/files
python ml/external/ieee/heldout_validation.py
```

## Sparkov

Trained on 1.43 million payments, threshold chosen on the next 73 days, scored once on the last 73 days (238,138
payments, 651 frauds).

| Model | ROC-AUC | PR-AUC | Caught / missed | False alarms |
|---|---|---|---|---|
| XGBoost | 0.989 | 0.596 | 555 / 96 | 3,578 |
| LightGBM | 0.985 | 0.546 | 559 / 92 | 4,707 |
| Random forest | 0.984 | 0.529 | 559 / 92 | 5,056 |
| CatBoost | 0.986 | 0.518 | 564 / 87 | 5,016 |
| Logistic regression | 0.922 | 0.157 | 541 / 110 | 31,832 |

Account alerts on the same days (133 compromised account-days out of 57,976):

| How accounts are flagged | Critical level | Critical and high |
|---|---|---|
| Unusual-behaviour detector, default settings | 13% precision, 35% recall | 12%, 72% |
| Same detector, tuned on validation days | 13% precision, 44% recall | 11%, 65% |
| Scores of the trained model (`--alerts supervised`) | 57% precision, 64% recall | 34%, 83% |

## TabFormer

Scored once on the last 955 days (224,061 payments, 175 frauds).

| Model | ROC-AUC | PR-AUC | Caught / missed | False alarms |
|---|---|---|---|---|
| XGBoost | 0.761 | 0.0056 | 107 / 68 | 56,703 |
| Random forest | 0.737 | 0.0030 | 110 / 65 | 74,267 |
| CatBoost | 0.735 | 0.0042 | 114 / 61 | 68,162 |
| Logistic regression | 0.724 | 0.0110 | 125 / 50 | 87,933 |
| LightGBM | 0.686 | 0.0019 | 116 / 59 | 71,706 |

61% of its fraud is online against 11% of honest payments, and the features do not include the payment channel.

## Using a public dataset yourself

```bash
python -m ml.datasets.catalog                                    # what is available and where to get it
python -m ml.datasets.prepare sparkov --path data/raw/sparkov    # check it and make a workspace
python -m ml.datasets.calibrate sparkov                          # tune the account detector on validation days
python -m ml.datasets.evaluate sparkov                           # train the five models and score them
```

These runs used the 15 behaviour features. The 13 history and 7 attack signals of the daily system came later.
