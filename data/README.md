# Predicting the Winner of Survivor

**Course:** Theory of Predictive Modeling  |  **Author:** *(your name)*  |  **Poster:** [`poster/`](poster/)

Predict, week by week, the probability that each remaining contestant wins a season of *Survivor* (US),
using only what has happened on the show so far, and report how uncertain that probability is.

![Win probabilities for season 46 after 11 tribal councils](figures/fig_predict_after11.png)

---

## 1. Problem statement

Survivor is the ultimate test of human capacity: physical, mental, social and emotional. Every season starts with about
18 players, and one is voted out at each tribal council until a single winner is left. The game rewards three things:

* **Outwit:** your social and strategic game, like alliances and how you vote
* **Outplay:** your performance in challenges
* **Outlast:** getting through each vote without being targeted

My question is simple: **after any given tribal council, what is the probability that each remaining player wins the
season?** I want that probability to update every week as new episodes air, and I want to show how uncertain it is.

---

## 2. Data

Three tables from the [survivoR2py](https://github.com/stiles/survivoR2py/tree/main/data/processed/csv)
project (see [`DATA.md`](DATA.md) for how to download them):

| File | Used for |
|---|---|
| `castaways.csv` | age, season, returning players, last day in the game, winner label |
| `vote_history.csv` | who voted for whom at each tribal council, who was voted out |
| `advantage_movement.csv` | idols and advantages found / received / played, with the day |

After cleaning, the training set is **45 finished seasons**. The latest season in my copy of the data had a
cast list but no votes yet, so it was used only for demonstration.

---

## 3. Methodology

### 3.1 From tables to a panel (no peeking at the future)
`build_panel()` walks through each season tribal council by tribal council. **Right before** each vote it
records one row for every player still in the game, using running counts that only include earlier events.
Then it adds that night's results to the counts. This prevents leakage of the future into the features.
One extra set of rows (`snapshot`) describes the state after the last known tribal council; that is what
is predicted.

### 3.2 Traits (features)
All traits are standardized (average 0, standard deviation 1) so their weights are comparable.

| Trait | Meaning |
|---|---|
| `age`, `returnee` | background: age, and whether the player has appeared in an earlier season |
| `votes_against_rate` | votes received divided by tribal councils attended (how targeted you are) |
| `majority_rate` | how often you voted for the person who went home (smoothed toward 50%) |
| `idols_found` | hidden immunity idols found so far |
| `adv_played`, `adv_held` | advantages played so far / currently held but unplayed |
| `tribals_attended` | tribal councils attended so far (exposure) |

### 3.3 Model class: conditional logit (softmax choice model)
Each remaining player gets a score, and scores become win probabilities that add up to 100%:

```
score_i      = sum_k  weight_k * trait_ik
P(i wins)    = exp(score_i) / sum_j exp(score_j)        (sum over players still in the game)
```

Each (season, tribal council) is one "who will win?" question. Only *differences* between players matter,
so traits that are identical for everyone in the group (e.g. how many players are left) cancel out.
For two players it reduces to ordinary logistic regression. It is the same functional form as a Boltzmann
distribution with the score playing the role of negative energy.

### 3.4 Loss function and fitting
The weights `w` minimize the **negative log-likelihood plus a ridge (L2) penalty**:

```
loss(w) = - sum over questions of log P(actual winner)  +  (penalty / 2) * |w|^2
```

* This is maximum likelihood for a categorical outcome, not least squares (least squares corresponds to
  Gaussian noise on a numeric output).
* The ridge term is equivalent to a Gaussian prior on the weights (MAP estimation). It shrinks the weights
  and fights overfitting when there are few winners.
* The minimum is found with `scipy.optimize.minimize`, given an analytic gradient
  `X^T (predicted chance - outcome) + penalty * w`.

### 3.5 Uncertainty
* The **Fisher information** (curvature of the loss at the best weights) gives approximate margins of
  error for each weight: `+/- 1.96 * sqrt(diag(inverse information))`.
* For a prediction, 2000 plausible weight vectors are drawn from a Gaussian with that covariance (a Laplace
  approximation), win chances are recomputed for each, and the 5th and 95th percentiles form the range.

### 3.6 Validation: leave-one-season-out cross-validation
Rows from the same season are not independent, so entire seasons are held out. For each finished season the
model is trained on all the **other** seasons and then asked to predict that season at the moments when
12, 8 and 5 players were left (130 test cases). The ridge penalty is chosen from {1, 10, 100, 1000} by
this procedure. Two scores are reported:

* **Log-loss** = average of `-log(probability given to the real winner)`. Lower is better and it punishes
  confident mistakes.
* **Top-1 accuracy** = how often the highest-ranked player won.

A random guess scores a log-loss of 2.061 and 13.6% accuracy on these test cases.

---

## 4. Results

### 4.1 Cross-validated performance (130 test cases, 45 seasons)

| Penalty | Log-loss | Picked the winner |
|---|---|---|
| 1 | 1.985 | 28.5% |
| **10 (chosen)** | **1.966** | **29.2%** |
| 100 | 1.981 | 26.2% |
| 1000 | 2.028 | 21.5% |
| *Random guess* | *2.061* | *13.6%* |

The model picks the winner about **twice as often as chance**. Too little penalty overfits (penalty 1) and
too much underfits toward a random guess (penalty 1000): the classic bias-variance tradeoff.

### 4.2 What the weights say (penalty 10, all 45 seasons)

| Trait | Weight | +/- (95%) | Ratio (weight / margin) | Odds multiplier per +1 SD |
|---|---|---|---|---|
| `idols_found` | +0.94 | 0.24 | 3.9 | x2.57 |
| `returnee` | +0.31 | 0.15 | 2.0 | x1.36 |
| `majority_rate` | +0.20 | 0.10 | 1.9 | x1.22 |
| `age` | -0.22 | 0.09 | 2.5 | x0.80 |
| `votes_against_rate` | -0.36 | 0.12 | 3.0 | x0.70 |
| `adv_played` | -0.44 | 0.15 | 3.1 | x0.64 |
| `adv_held` | -0.62 | 0.22 | 2.9 | x0.54 |
| `tribals_attended` | -0.73 | 0.25 | 2.9 | x0.48 |

![Weights with 95% margins of error and ratios](figures/fig_weights.png)

The ratio is the weight divided by its margin of error. A big ratio means the weight is clearly different from zero; a ratio near 1 means it could easily be zero.

Notes: the three idol/advantage traits are correlated (`adv_held` is roughly found minus played), so read
them together, not one at a time. These are **associations**, not proof of cause.

### 4.3 What mattered when choosing traits (exploratory)
Leave-one-season-out test at penalty 10:

| Trait set | Log-loss | Picked the winner |
|---|---|---|
| All 11 candidate traits (incl. immunity wins and two alliance-network scores) | 1.987 | 26.9% |
| Without the two alliance-network scores | 1.974 | 27.7% |
| Without idol/advantage traits | 2.049 | 16.2% |
| **Final 8-trait model** | **1.966** | **29.2%** |

Idols and advantages carry most of the signal; the alliance-network scores did not help. **Caveat:** the final
set was chosen after looking at these same results, so its 29.2% is somewhat optimistic.

### 4.4 Case study: season 46 replayed after 11 tribal councils (6 players left)
Trained on every *other* season; only the first 11 tribal councils of season 46 are used.

| Player | Win chance | 5%-95% range |
|---|---|---|
| Liz | 24.1% | 21.9-26.2% |
| Charlie | 23.5% | 21.4-25.4% |
| Maria | 22.9% | 18.4-28.1% |
| Ben | 11.7% | 10.0-13.5% |
| **Kenzie (actual winner)** | **10.8%** | 9.2-12.5% |
| Q | 7.0% | 5.7-8.6% |

The favorite did not win; the eventual winner was ranked 5th of 6 (an equal-chance baseline is 16.7%).
This is typical of the model's modest accuracy: use the output as probabilities, not as a pick.

![Season 46 replay](figures/fig_trend_replay_s46.png)

### 4.5 Alliance maps (descriptive; not used by the model)
`alliances(46)` shows who voted with whom each week (yellow = same vote, purple = different, grey = not both
voting), with players ordered so allies sit together.

![Alliance summary, season 46](figures/fig_alliances_s46_summary.png)

---

## 5. Repository structure

```
survivor-winner-prediction/
├── README.md              <- this file
├── requirements.txt       <- Python packages needed
├── survivor_model.py      <- the whole analysis (documented, one file)
├── DATA.md                <- where to get the three csv files (not included)
├── .gitignore
├── figures/               <- example output plots used in this README
└── poster/                <- the project poster
```

## 6. How to run

1. Install Python 3.10 or newer and the packages: `pip install -r requirements.txt`
2. Download the three csv files into the same folder as `survivor_model.py` (see [`DATA.md`](DATA.md)).
3. Open `survivor_model.py` (Spyder works well) and run the whole file. Section 5 at the bottom decides what runs:

```python
penalty = tune()                  # pick the best penalty with leave-one-season-out testing (~4 seconds)
predict(46, after=11)             # predict season 46 as it looked after 11 tribal councils (a fair test)
# predict(47)                     # the season you are watching: latest state of the game
# replay(46)                      # predictions after every tribal council of a finished season
# alliances(46)                   # who-voted-with-whom plots
show_weights()                    # what each trait is worth, with margins of error
```

A `#` switches a line off; remove it to switch the line on. From a terminal: `python survivor_model.py`.
If the csv files are in a different folder, change `folder = ""` near the top of the script.

**Functions**

| Function | What it does |
|---|---|
| `build_panel()` | turns the three tables into one row per player per tribal council |
| `fit(df, penalty)` | learns the weights (and the Fisher information) |
| `predict(season, after=None)` | prints and plots win probabilities with 5%-95% ranges |
| `replay(season)` | predicts a finished season after every tribal council, filling the trend plot |
| `tune()` | leave-one-season-out cross-validation to choose the penalty |
| `show_weights()` | weights with margins of error |
| `alliances(season)` | who-voted-with-whom plots |

### Weekly use during a live season
1. Download fresh copies of the csv files into the same folder as the script (or add the new episode's rows).
2. Run `predict(<season number>)`. Each run is saved to `predictions_log.csv`, so the right-hand plot shows
   how every player's odds moved week to week.

The 5%-95% ranges come from random draws, so they can change slightly from run to run. The code was tested with Python 3.10 and 3.12.

---

## 7. Limitations and honest caveats

* **Small data:** ~45 winners. The reported accuracy has noise of several percentage points.
* **Optimism:** the same cross-validation picks the penalty and reports accuracy, and the trait set was chosen
  after inspecting results. Nested cross-validation would remove this bias.
* **Independence assumption:** a softmax model assumes the odds ratio between two players does not depend on who
  else is in the game (independence of irrelevant alternatives), which probably does not hold exactly (e.g.
  close allies can split a vote).
* **Linear scores:** no interactions (for example, "an idol matters more after the merge").
* **Narrow uncertainty ranges:** they only reflect uncertainty in the weights, not model misspecification, so
  they understate real uncertainty.
* **Missing information:** no challenge results beyond what is in these tables, no confessionals / edit
  visibility, and no social or physical attributes.
* **Association, not causation.**

## 8. Connections to the course

* **Learning vs control:** this is a learning problem (estimate a predictive model from data). A control
  version would ask what a player should *do* (e.g. when to play an idol) to maximize their chance.
* **Methods:** maximum likelihood, regularization, cross-validation, Laplace approximation, Fisher information.
* **Uncertainty:** propagated from weight uncertainty into win probabilities.
* **Coarse graining:** raw voting records are compressed into a handful of summary traits; the ridge penalty
  controls effective model complexity.

## 9. Related work and sources

* Data: [survivoR2py](https://github.com/stiles/survivoR2py) (a Python copy of the
  [survivoR](https://github.com/doehm/survivoR) dataset).
* Prior projects I read about while planning (summarized from my own notes, not re-verified): a UCLA DataRes
  project using random forest and SVM models to predict who is invited back (about 81% accuracy), and an
  analysis by Jeff Pittman in SAS Viya reporting that idols played were the main factor in swinging jury votes.

## 10. License
*(Add a license of your choice, e.g. MIT, if you want others to reuse the code.)*
