# Merchant Shield AI

**An explainable payment fraud detection system that retrains itself every night.**

Final-year B.Tech project, Department of Computer Science and Engineering, at an autonomous college under
Visvesvaraya Technological University (VTU).

[![CI](https://github.com/KunalMK25/merchantshield-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/KunalMK25/merchantshield-ai/actions/workflows/ci.yml)
[![Nightly retraining](https://github.com/KunalMK25/merchantshield-ai/actions/workflows/nightly.yml/badge.svg)](https://github.com/KunalMK25/merchantshield-ai/actions/workflows/nightly.yml)

![A whole day of payments on the Live page](docs/screenshots/live.png)

Merchant Shield AI scores every payment from 0 to 100, says why, names the attack if it recognises one, and recommends
whether to allow, check or stop it. Every midnight a new day of payments arrives, five models learn from it and compete,
and the best one, the day's **hero model**, scores payments from then on.

**Live site:** <https://merchantshield-ai.onrender.com> (it sleeps when unused, so the first visit takes about a minute)

> All payments in the system are simulated. It recommends actions and never touches real money or accounts.

## Contents

[Abstract](#abstract) · [Problem statement](#problem-statement) · [Existing solutions](#existing-solutions) ·
[Proposed solution](#proposed-solution) · [Objectives](#objectives) · [Features](#features) ·
[Screenshots](#screenshots) · [Architecture](#architecture) · [Tech stack](#tech-stack) · [Dataset](#dataset) ·
[Methodology](#methodology) · [Results](#results) · [Getting started](#getting-started) ·
[Hosting](#hosting) · [Project structure](#project-structure) · [API](#api) · [Testing](#testing) ·
[Limitations](#limitations) · [Future work](#future-work) · [References](#references)

## Abstract

Fraud in digital payments is rare, keeps changing, and has to be judged in moments. A model trained once goes out of
date, and a bare score does not tell a merchant what to do. This project builds a complete system around the model: 35
signals computed for each payment, a nightly contest between five machine learning models, plain rules for five kinds of
attack, an explanation for every score, a fixed policy that turns the score into an action, and monitoring for changes
in the data and for unusual accounts. On ten later days of simulated payments that it had not learned from, the hero of
26 December 2026 (CatBoost) reached 92.4% precision, 84.0% recall and an F1 score of 88.0%.

## Problem statement

> To design and build a system that detects fraudulent payments and attacks on payments, explains each decision, and
> keeps itself up to date as payment behaviour changes, while leaving the final decision to a person.

What makes this hard:

- **Fraud is rare.** About 1 payment in 76 here. A model that calls everything honest is almost 99% accurate and catches
  nothing, so accuracy alone says little.
- **Both mistakes cost.** A missed fraud loses money. A false alarm bothers an honest customer.
- **Behaviour changes.** Spending habits and fraud tricks move on, and a model trained once slowly goes stale.
- **Some attacks look normal.** If the amount or receiver is changed on the way, the customer, device and place can all
  be the usual ones.
- **Decisions need reasons.** An analyst cannot act on, or defend, a number without an explanation.

## Existing solutions

| Approach | How it works | What it leaves open |
|---|---|---|
| Hand-written rules | Fixed limits, such as "block above ₹50,000" or "block after three failures" | Easy to read, but someone has to keep updating them, and fraud just under a limit passes |
| Commercial tools, for example Stripe Radar [1] | Machine learning scores each payment, and businesses can add their own rules | Work well, but the models are private, so they cannot be studied, retrained or compared |
| A single trained model, common in student and research work | One classifier trained and tested on one public dataset | Often ends at a score: no action, no attack name, no retraining |
| Research on changing fraud [2] | Shows that rare fraud, changing behaviour and late labels must be handled together | Describes the learning method, not a full working system |
| Limits set by the payment network | For example, person-to-person UPI collect requests were stopped from October 2025 to reduce fraud [3] | Closes one route for everyone, and cannot judge a single payment |

## Proposed solution

Merchant Shield AI joins these ideas in one open system:

1. **Score** each payment from the customer's own past behaviour.
2. **Check** it against five attack rules, which can make the decision stricter but never softer.
3. **Explain** the score with SHAP, which shows how much each signal pushed it up or down.
4. **Decide** with a short, fixed policy that a person can read.
5. **Learn** again every night, compare five models on the same data, and put the best one to work.
6. **Watch** for changes in the data and for accounts that stop behaving like themselves, and send those to an analyst.

## Objectives

- Detect fraud with precision and recall both above 70% on payments the model has not seen.
- Recognise five attacks on the payment itself and name them.
- Give a reason for every score.
- Retrain, compare and update the model every day with no one present.
- Show everything in a dashboard that someone without a technical background can follow.
- Keep a person in charge: the system recommends, a person has the final say.

## Features

**Live payments.** The whole day flows across the screen, and every payment can be filtered and opened. Green is allowed,
yellow is in between, red is stopped.

**Payment story.** Every payment opens with a summary in plain sentences: what happened, whether it is normal for this
customer, how risky it is and why, and what was decided. Below it, a short animation shows what happened, followed by its score, attack checks, what
was unusual, account alerts and record. Red appears only on a payment that was stopped.

**Human review.** Every yellow and red payment waits here for a person, riskiest first. They open it, look at the evidence
and approve it, deny it or keep investigating. Each decision is kept with a name, a time and an optional note.

**Attack detection.** Five attacks, each with its own rule:

| Attack | What gives it away |
|---|---|
| Man in the middle | The amount (by more than 20%) or the receiver differs from what the customer first saw |
| Copied payment | The payment reference was already used |
| Fake request | A stranger asks for money minutes after a real payment |
| Popup or redirect | The payment finished on a page that is not trusted |
| Session takeover | The payment started on one device and finished on another |

**Daily hero.** Five models compete every night. The page shows the winner, all the scores, and how today compares with
yesterday.

**Score a payment.** Try a ready-made or your own payment, and the day's hero scores and explains it.

**Drift.** Each new day is compared with recent ones to see if the data is moving away from what the model learned.

**Alerts.** Unusual accounts go to an analyst, who can place a hold, dismiss, release or close. These actions are
simulated, and each is recorded with a name and time.

**Records.** Every model change, nightly run and scored payment can be looked up later.

## Screenshots

| | |
|---|---|
| ![Man in the middle](docs/screenshots/man-in-the-middle.png) **A man-in-the-middle attack, stopped.** The amount was changed on the way. | ![Unlike the customer](docs/screenshots/unlike-customer.png) **Not an attack, but unlike this customer.** A device and a region never seen before. |
| ![Daily hero](docs/screenshots/hero.png) **Daily hero.** The night's winner, two days compared, and the contest. | ![Score a payment](docs/screenshots/score.png) **Score a payment.** A new device in a new region needs a check. |
| ![Stopped payments](docs/screenshots/payments.png) **All payments.** Filtered to the ones that were stopped. | ![Attacks](docs/screenshots/attacks.png) **Attacks.** How each one works, and how many were caught. |
| ![Drift](docs/screenshots/drift.png) **Drift.** How far the day moved, and which accounts look unusual. | ![Alerts](docs/screenshots/alerts.png) **Alerts.** The queue an analyst works through. |
| ![Human review](docs/screenshots/human-review.png) **Human review.** The payments waiting for a person. | ![Decision](docs/screenshots/decision.png) **The final say.** The evidence, and a person's decision on it. |

## Architecture

**Scoring one payment**

```mermaid
flowchart LR
    P[Payment and the<br/>customer's history] --> F[35 signals]
    F --> M[Today's hero model]
    F --> R[Five attack rules]
    M --> S[Score 0 to 100]
    M --> X[Reasons from SHAP]
    S --> D[Decision policy]
    R --> D
    D --> A{{Allow, check or stop}}
    D --> L[(Record)]
    X --> L
```

**The nightly run**

```mermaid
flowchart LR
    G[New day of payments] --> T[Train five models]
    T --> C{Best F1 score on<br/>validation days}
    C --> H[(Model registry:<br/>today's hero)]
    G --> DR[Drift check]
    G --> AN[Unusual accounts]
    AN --> Q[(Alerts)]
    Q --> HU{{Analyst decides}}
    H --> W[Website]
    DR --> W
    Q --> W
```

**Where it runs**

```mermaid
flowchart LR
    GA[GitHub Actions<br/>every midnight, India time] -- new results --> RL[(Release file:<br/>nightly)]
    RL -- loaded within minutes --> SITE[Website: FastAPI and React<br/>in one Docker container]
    SITE --> U[Browser]
```

No personal computer has to be on. The training runs on GitHub's machines and the website picks up the results.

## Tech stack

| Part | Technology |
|---|---|
| Machine learning | Python, scikit-learn, LightGBM, XGBoost, CatBoost, SHAP |
| Data | pandas, NumPy, SciPy |
| Backend | FastAPI, Pydantic, SQLAlchemy, SQLite |
| Frontend | React 19, Vite, Motion, Canvas and SVG |
| Automation | GitHub Actions |
| Hosting | Docker, Render |
| Testing | pytest, FastAPI TestClient, oxlint |

## Dataset

Real payment data is private, so the system generates its own, shaped after three public datasets:

| Public dataset | What was taken from it |
|---|---|
| Sparkov | How often people pay by card, for what, how amounts vary, and when fraud happens |
| IBM TabFormer [4] | A second kind of card customer, day and night rhythm, failed payments |
| PaySim [5] | Size and timing of person-to-person transfers |

These three are themselves simulated by their authors. Only their patterns are used, scaled to rupees. Devices, regions,
payment sessions and the five attacks are added by this project.

| | |
|---|---|
| Customers | 2,200 |
| History at the start | 60 days, about 210,000 payments |
| Added every night | One day, about 3,500 payments |
| Fraud | About 1.3% of payments |
| Ways to pay | UPI 48%, card 40%, net banking 8%, wallet 4% |

Some attacks hide their traces, and some honest payments look suspicious (a friend splitting a bill, a tip, a retry), so
the task is not made easy on purpose.

## Methodology

**1. Signals.** Each payment becomes 35 numbers, using only that payment and what came before it, so the model never sees
the future.

| Group | Count | Examples |
|---|---|---|
| Behaviour | 15 | Amount compared with the customer's average, payments in the last 5, 30 and 60 minutes, new device, new region, time of day |
| Recent history | 13 | Payments and failures in the last 24 hours, tiny test payments, how familiar the device and receiver are |
| Attack | 7 | Reused reference, changed amount or receiver, untrusted page, device changed midway |

**2. Split by time.** The latest 10 days are kept for testing, the 10 before them for validation, and the rest for
training. For the 26 December run: 146,643 / 35,571 / 34,549 payments.

**3. Contest.** Logistic regression, random forest, LightGBM, XGBoost and CatBoost train on the same data. Each gets the
threshold with the best F1 score on the validation days that still catches at least 80% of the fraud there. The highest
F1 wins. Logistic regression is there for comparison and cannot become the hero, because the explanations are built for
tree models. The test days never influence the choice.

**4. Decision policy.** The first line that matches is used:

| Score | Recommendation |
|---|---|
| 80 or more | Stop for review |
| At or above the hero's threshold | Ask for extra verification |
| 15 or more, and the amount is ₹25,000 or more | Ask for extra verification |
| 15 or more | Allow and watch |
| Below 15 | Allow |

One matched attack rule asks for verification at least. Two together, or a changed receiver, stop the payment.

**5. Explanations.** SHAP [6] splits the score into the push from each signal. The app checks that the parts add up to the
model's own score and turns the largest into sentences.

**6. Monitoring.** Drift is measured with the population stability index: under 0.10 is stable, over 0.25 is drift.
Unusual accounts are found with an Isolation Forest [7] plus five readable signs, comparing each customer with their own
past.

More detail: [decision policy](docs/decision_engine.md), [explanations](docs/explainability.md),
[API](docs/api.md), [results on public datasets](docs/external_validation.md).

## Results

**The contest of 26 December 2026**, scored on ten later days that no model learned from (34,549 payments):

| Model | F1 that decides (validation) | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| **CatBoost (hero)** | **91.5%** | **92.4%** | **84.0%** | **88.0%** | **99.7%** |
| LightGBM | 91.2% | 95.6% | 79.9% | 87.1% | 99.7% |
| Random forest | 90.2% | 92.4% | 81.0% | 86.3% | 99.7% |
| XGBoost | 90.0% | 94.0% | 81.4% | 87.3% | 99.7% |
| Logistic regression | 83.8% | 80.2% | 70.0% | 74.7% | 99.4% |

*Precision*: of the payments flagged, how many were fraud. *Recall*: of all the fraud, how much was caught. *F1*: one
number that is high only when both are.

**The hardest test.** Models trained the night before, scored on a brand-new day (3,522 payments, 49 of them fraud):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Random forest | 84.8% | 79.6% | 82.1% |
| LightGBM | 94.6% | 71.4% | 81.4% |
| CatBoost | 90.0% | 73.5% | 80.9% |
| XGBoost | 89.2% | 67.3% | 76.7% |
| Logistic regression | 68.9% | 63.3% | 66.0% |

**What happened that day:** 3,449 payments allowed, 41 in between and 32 stopped. 12 of the 14 attacks were caught.

**Do the attack signals help?** The original 15-signal models were trained with and without the attack signals and tested
on later payments holding 125 attacks. XGBoost caught 84 without them and 114 with them.

**Real data.** On IEEE-CIS, 590,540 real online payments, a retrained model caught 79.8% of the fraud but with only 6.3%
precision, and the model trained on simulated data failed without retraining. The high scores above are therefore scores
on simulated payments, not a promise about real ones. See [the full results](docs/external_validation.md).

## Getting started

You need Python 3.12 or newer and Node.js 22.12 or newer. On a Mac, also run `brew install libomp`.

```bash
git clone https://github.com/KunalMK25/merchantshield-ai.git
cd merchantshield-ai

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

npm --prefix frontend ci
npm --prefix frontend run build

python -m ml.data.blend --prepare                        # 60 days of payments
python -m ml.retrain.job --workspace blend --catch-up    # up to yesterday, and pick the hero

python -m uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000>. While it is open, the app also does its own nightly run at midnight.

**With Docker:** `docker compose up --build`, then open the same address.

**Start from the newest nightly results** instead of making your own (use this in place of the two `ml` commands):

```bash
python -m ml.retrain.snapshot fetch https://github.com/KunalMK25/merchantshield-ai/releases/download/nightly/blend.tar.gz
```

Settings, all optional, are described in [.env.example](.env.example).

## Hosting

Both parts run on free plans.

**Nightly run, on GitHub.** [nightly.yml](.github/workflows/nightly.yml) is set for a little after midnight in India,
though GitHub can start it a few hours late. It adds the day that just ended, so on Monday the newest day is Sunday. It loads
the results so far, adds every missing day, retrains, and saves the new results in the
[nightly release](https://github.com/KunalMK25/merchantshield-ai/releases/tag/nightly). If GitHub skips a night, the next
run fills the gap. To start one by hand: **Actions → Nightly retraining → Run workflow**.

**Website, on Render:** <https://merchantshield-ai.onrender.com>

It updates itself on every push to this repository. To host your own copy:

1. Sign in to [render.com](https://render.com) with GitHub.
2. Choose **New → Blueprint** and pick this repository. [render.yaml](render.yaml) has all the settings.
3. Wait for the first build, then open the address Render shows.

The free website sleeps after about 15 minutes without visitors. The next visit wakes it, which takes a minute or so, and
it loads the newest nightly results as it starts. While it is awake it looks for newer ones every 10 minutes. Analyst
actions made on it are lost when it restarts or loads a new night. If
`MS_ANALYST_TOKEN` is set under **Environment**, those actions need that token; the blueprint creates one.

## Project structure

```
merchantshield-ai/
├── backend/            API: scoring, live payments, models, monitoring, alerts
├── frontend/           Dashboard (React)
├── ml/
│   ├── data/           Payment generator
│   ├── features/       The 35 signals
│   ├── contest/        The five models and how the winner is chosen
│   ├── registry/       Which model is in use, and its history
│   ├── retrain/        Nightly run, and saving and loading its results
│   ├── threats/        Attack rules and simulated attacks
│   ├── evaluation/     Decision policy, explanations, cost of mistakes
│   ├── monitoring/     Drift and unusual accounts
│   ├── cases/          Alerts, holds and their history
│   ├── datasets/       Loading public datasets
│   ├── external/       Test on real IEEE-CIS data
│   ├── training/       The original study
│   └── models/         The original model
├── tests/              Automated tests
├── docs/               Details and screenshots
├── scripts/            Takes the screenshots
├── .github/workflows/  Checks on every push, and the nightly run
├── Dockerfile, docker-compose.yml, render.yaml
└── requirements.txt
```

## API

Interactive documentation is at `/docs` while the app runs.

| Endpoint | Purpose |
|---|---|
| `POST /risk/evaluate` | Score, explain, decide and record one payment |
| `POST /risk/score`, `POST /risk/explain` | Only the score, or only the explanation |
| `GET /threats/live`, `GET /threats/payments/{id}` | The latest day, and one payment in full |
| `GET /threats/scenarios`, `GET /threats/signal-study` | Example attacks, and the test of the attack signals |
| `GET /registry/champion`, `/registry/runs`, `/registry/events` | Model in use, contests, changes |
| `GET /retrain/status`, `/retrain/log`, `/retrain/comparison` | Nightly runs, and yesterday against today |
| `GET /monitoring/drift/latest`, `/monitoring/anomalies/latest` | Drift and unusual accounts |
| `GET /cases/reviews`, `POST /cases/payments/{id}/review` | People's decisions on held-back payments |
| `GET /cases/alerts`, `POST /cases/alerts/{id}/hold` and `/dismiss` | Alerts, and decisions on them |
| `POST /cases/accounts/{id}/release` and `/close` | Decisions on held accounts |
| `GET /audit-log`, `GET /model/info`, `GET /health` | Records, model details, status |

## Testing

```bash
python ml/data/generate_synthetic.py && python ml/features/build_features.py    # once, data the tests use
pytest
```

587 tests pass, and 16 more need the IEEE-CIS files and are skipped without them. They cover the signals (including that none looks into the future), the contest, the
decision policy and its limits, explanations, attack rules, drift, alerts, the nightly run and every API endpoint. GitHub
runs them on every push, and also builds the Docker image and checks that the website starts from it.

## Limitations

- The payments are simulated, so the scores show how well the system handles this simulation. Results on real payments
  were much weaker.
- Real fraud is often confirmed weeks later. Here the answers are known at once, which makes nightly learning easier than
  it would be in practice.
- The attack rules see signs in the payment details. They do not inspect network traffic.
- More nights do not mean ever-higher scores. New days keep the model current, but the scores level off.
- There is no login. Analyst actions are protected only by one shared token.
- It is built for one server and files on disk, not for large payment volumes.

## Future work

- Train and test on real payment data from a partner, with late labels.
- Add signals about the shop and the link between accounts, to find groups working together.
- Learn from analyst decisions.
- Add user accounts and roles for analysts.
- Move the storage to a full database to handle more payments.

## References

1. Stripe, [Radar: risk evaluation](https://docs.stripe.com/radar/risk-evaluation).
2. A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi,
   [Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf),
   IEEE Transactions on Neural Networks and Learning Systems, 2018.
3. Business Today, [NPCI to tighten UPI rules: peer-to-peer collect feature to end in October](https://www.businesstoday.in/personal-finance/banking/story/npci-to-tighten-upi-rules-peer-to-peer-collect-feature-to-end-in-october-489244-2025-08-13),
   August 2025.
4. I. Padhi et al., Tabular Transformers for Modeling Multivariate Time Series, ICASSP 2021.
5. E. A. Lopez-Rojas, A. Elmir, S. Axelsson, PaySim: A Financial Mobile Money Simulator for Fraud Detection, EMSS 2016.
6. S. Lundberg, S.-I. Lee, A Unified Approach to Interpreting Model Predictions, NeurIPS 2017.
7. F. T. Liu, K. M. Ting, Z.-H. Zhou, Isolation Forest, ICDM 2008.
8. T. Chen, C. Guestrin, XGBoost: A Scalable Tree Boosting System, KDD 2016.
9. G. Ke et al., LightGBM: A Highly Efficient Gradient Boosting Decision Tree, NeurIPS 2017.
10. L. Prokhorenkova et al., CatBoost: Unbiased Boosting with Categorical Features, NeurIPS 2018.

## Project guide

Head of the Department, Computer Science and Engineering.
