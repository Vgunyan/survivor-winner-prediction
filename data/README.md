# Predicting the Winner of Survivor

Theory of Predictive Modeling | Veronica Gunyan

This project predicts, week by week, the chance that each remaining player wins a season of Survivor (US), and shows how uncertain that chance is.

![Win chances for season 46 after 11 tribal councils](figures/fig_predict_after11.png)

## 1. Problem statement

Survivor is the ultimate test of human capacity: physical, mental, social and emotional. Every season starts with about 18 players, and one is voted out at each tribal council until a single winner is left. The game rewards three things:

* **Outwit:** your social and strategic game, like alliances and how you vote
* **Outplay:** your performance in challenges
* **Outlast:** getting through each vote without being targeted

My question: **after any given tribal council, what is the probability that each remaining player wins the season?** I want that probability to update every week as new episodes air, and I want to show how uncertain it is.

## 2. Data

Three tables from the [survivoR2py](https://github.com/stiles/survivoR2py/tree/main/data/processed/csv) project (see [DATA.md](DATA.md) for how to get them):

| File | What I use it for |
|---|---|
| `castaways.csv` | age, season, returning players, last day in the game, who won |
| `vote_history.csv` | who voted for whom, who was voted out |
| `advantage_movement.csv` | idols and advantages found, received and played, and when |

That gives 45 finished seasons to learn from.

## 3. Methodology

**Building the table.** I go through each season one tribal council at a time. Right before each vote, I write one row for every player still in the game, using only what had happened up to that point. Then I update the counts with that vote's result. This way the model never sees the future.

**The 8 traits.** All are standardized so the weights can be compared.

| Trait | What it is |
|---|---|
| `age` | the player's age |
| `returnee` | 1 if they were on an earlier season |
| `votes_against_rate` | votes received per tribal attended (how targeted you are) |
| `majority_rate` | how often you voted for the person who went home |
| `idols_found` | idols found so far |
| `adv_played` | advantages played so far |
| `adv_held` | advantages held but not played yet |
| `tribals_attended` | tribal councils attended so far |

**The model.** Each player gets a score, and softmax turns everyone's scores into win chances that add up to 100%:

```
score  = (weight1 x trait1) + (weight2 x trait2) + ... for all 8 traits
chance = exp(score) / (sum of exp(score) for everyone still in the game)
```

A higher score means a bigger share. This is the same form as a Boltzmann distribution in physics, with the score as a negative energy.

**Fitting.** I pick the weights that give the real winners in past seasons the highest chances (maximum likelihood). A ridge penalty keeps the weights small, because there are only about 45 winners and without it the model would memorize them. The search is done with `scipy.optimize.minimize`.

**Uncertainty.** The Fisher information tells me how well the data pins down each weight. That gives a margin of error on every weight. For the ranges on a prediction, I draw 2000 possible sets of weights, work out the chances for each, and take the 5th and 95th percentiles.

**Testing.** I leave one season out at a time. I train on all the other seasons, then predict the hidden one at the moments when 12, 8 and 5 players were left (130 test cases). The same test picks the penalty from 1, 10, 100 and 1000. I report two scores:

* **Log-loss:** how much chance the model gave the real winner, on average. Lower is better.
* **Accuracy:** how often the model's top pick was the winner.

## 4. Results

### 4.1 How well it works

| Penalty | Log-loss | Picked the winner |
|---|---|---|
| 1 | 1.985 | 28.5% |
| **10 (chosen)** | **1.966** | **29.2%** |
| 100 | 1.981 | 26.2% |
| 1000 | 2.028 | 21.5% |
| *Random guess* | *2.061* | *13.6%* |

The model picks the winner about twice as often as a random guess. A penalty that is too small overfits, and one that is too big squashes everything toward a random guess.

### 4.2 What the weights say

| Trait | Weight | +/- | Ratio |
|---|---|---|---|
| `idols_found` | +0.94 | 0.24 | 3.9 |
| `returnee` | +0.31 | 0.15 | 2.0 |
| `majority_rate` | +0.20 | 0.10 | 1.9 |
| `age` | -0.22 | 0.09 | 2.5 |
| `votes_against_rate` | -0.36 | 0.12 | 3.0 |
| `adv_played` | -0.44 | 0.15 | 3.1 |
| `adv_held` | -0.62 | 0.22 | 2.9 |
| `tribals_attended` | -0.73 | 0.25 | 2.9 |

![Weights with margins of error](figures/fig_weights.png)

A positive weight goes with winning and a negative one goes against. The +/- is the 95% margin of error. The ratio is the weight divided by its margin, so a big ratio means the weight is clearly not zero and a ratio near 1 means it could easily be zero.

The three idol and advantage traits are related to each other, so read them together. These are associations from past seasons, not proof of cause.

### 4.3 Which traits helped

| Traits used | Log-loss | Picked the winner |
|---|---|---|
| All 11 I tried (including immunity wins and two alliance scores) | 1.987 | 26.9% |
| Without the two alliance scores | 1.974 | 27.7% |
| Without idols and advantages | 2.049 | 16.2% |
| **Final 8 traits** | **1.966** | **29.2%** |

Idols and advantages carry most of the signal, and the alliance scores didn't help. I picked the final traits after seeing these results, so the 29.2% is a little optimistic.

### 4.4 Example: season 46 after 11 tribal councils

Six players were left. The model was trained on the other seasons only.

| Player | Win chance | 5%-95% range |
|---|---|---|
| Liz | 24.1% | 21.9-26.2% |
| Charlie | 23.5% | 21.4-25.4% |
| Maria | 22.9% | 18.4-28.1% |
| Ben | 11.7% | 10.0-13.5% |
| **Kenzie (the actual winner)** | **10.8%** | 9.2-12.5% |
| Q | 7.0% | 5.7-8.6% |

The model saw a three-way race, and the real winner was fifth of six. That's why the output should be read as chances and not as a pick.

`show_contributions(46, after=11)` shows where those chances come from. Each cell is a trait's weight times the player's standardized trait value, and a row adds up to the player's score. For example, Maria's idols found adds +1.49, but her advantages played takes off -1.43, so they nearly cancel. Tribals attended is the biggest drag for everyone, and it hurts Kenzie and Q the most because they've been to the most.

![What each trait added to each player's score](figures/fig_contributions_s46_after11.png)

`show_traits(46, after=11)` shows the standardized values behind it, where 0 is the average player, with each trait's weight above its column.

![Standardized trait values](figures/fig_traits_s46_after11.png)

![Season 46 replay](figures/fig_trend_replay_s46.png)

### 4.5 Alliance maps

`alliances(46)` shows who voted with whom (yellow = same vote, purple = different vote, grey = not both voting). This is just for looking at and isn't used by the model.

![Alliance summary, season 46](figures/fig_alliances_s46_summary.png)

## 5. Files

```
survivor-winner-prediction/
├── README.md
├── requirements.txt       packages needed
├── survivor_model.py      all the code
├── DATA.md                where to get the csv files (not included)
├── .gitignore
└── figures/               plots used in this README
```

## 6. How to run

1. Install the packages: `pip install -r requirements.txt`
2. Put the three csv files in the same folder as `survivor_model.py` (see [DATA.md](DATA.md)).
3. Open `survivor_model.py` in Spyder and run the whole file. The lines at the bottom decide what runs:

```python
penalty = tune()
predict(46, after=11)
# predict(47)
# replay(46)
alliances(46)
show_weights()
show_contributions(46, after=11)
show_traits(46, after=11)
```

A `#` switches a line off, and removing it switches the line on. If the csv files are somewhere else, change `folder = ""` near the top.

| Function | What it does |
|---|---|
| `tune()` | picks the penalty by leaving one season out at a time |
| `predict(season, after)` | prints and plots win chances with ranges |
| `replay(season)` | predicts a finished season after every tribal, which fills in the trend plot |
| `show_weights()` | weights with margins of error and ratios |
| `show_contributions(season, after)` | what each trait added to each remaining player's score |
| `show_traits(season, after)` | each remaining player's standardized trait values and the weights |
| `alliances(season)` | who voted with whom |

**Weekly use during a season:** download fresh csv files, then run `predict(<season number>)`. Every run is saved to `predictions_log.csv`, so the trend plot shows how each player's chance moved week to week. The ranges come from random draws, so they can change slightly each run.

## 7. Limitations

* **Small data:** only about 45 winners, so the accuracy has a few points of noise.
* **A little optimistic:** the same test picked the penalty and reported accuracy, and I chose the traits after looking at results.
* **Players treated separately:** the model assumes the odds between two players don't depend on who else is left, which probably isn't exactly true.
* **No interactions:** for example, an idol might matter more after the merge, and the model can't capture that.
* **Ranges are too narrow:** they only reflect uncertainty in the weights, not a model that's wrong.
* **Outplay is barely captured:** I tested immunity wins and they didn't help, so challenge skill is mostly missing.
* **Association, not cause.**

## 8. Connections to the course

* **Learning vs control:** this is a learning problem, estimating a model from data. A control version would ask what a player should do to improve their chances.
* **Methods:** maximum likelihood, regularization, cross-validation and Fisher information.
* **Uncertainty:** the uncertainty in the weights carries through to the win chances.
* **Coarse graining:** the voting records are boiled down to 8 summary traits.

Data from [survivoR2py](https://github.com/stiles/survivoR2py), a Python copy of the [survivoR](https://github.com/doehm/survivoR) dataset.