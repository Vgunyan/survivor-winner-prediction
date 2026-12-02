# Survivor winner predictor
# =========================
#
# Predicts the probability that each remaining contestant wins a season of Survivor (US).
#
# The model
# ---------
# A ridge-regularized *conditional logit* (also called a softmax / multinomial logit / Luce choice model).
# At every tribal council each remaining player gets a score
#
# score = sum(weight * trait)
#
# and the scores of everyone still in the game are turned into win probabilities that add up to 100%:
#
# P(player i wins) = exp(score_i) / sum_j exp(score_j)
#
# The weights are learned from past seasons by maximum likelihood with a ridge (L2) penalty, which keeps the
# model simple because there are only ~45 winners to learn from.
#
# Data (not included in this repository - see DATA.md)
# -----------------------------------------------------------
# castaways.csv, vote_history.csv, advantage_movement.csv      (survivoR2py / survivoR)
# Put them in the same folder as this script.
#
# How to run
# ----------
# Open this file in Spyder (or any Python environment), choose what to run with the lines at the very bottom
# (section 5), and run the whole file. Everything else is automatic.
#
# Outputs
# -------
# * a printed table of win probabilities with a 5%-95% uncertainty range
# * plots (shown on screen, never saved automatically)
# * predictions_log.csv - every prediction made, used for the "how the odds moved" trend plot
#
# Sections
# --------
# 1. load the three csv files
# 2. build one row per player per tribal council (uses only information from BEFORE that tribal council)
# 3. the model (softmax choice model + Fisher information)
# 4. functions you can run: predict, replay, alliances, show_weights, tune
# 5. choose what to run

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# folder holding the three csv files ("" = same folder as this script)
folder = ""
# ridge penalty: bigger = simpler model. tune() (section 5) picks the best value.
penalty = 10

# The traits (features) the model is allowed to use. All are standardized (average 0, spread 1) below.
# background
features = ["age", "returnee",
            # social: how targeted you are / vote with majority
            "votes_against_rate", "majority_rate",
            # strategic: idols and advantages
            "idols_found", "adv_played", "adv_held",
            # exposure: tribal councils attended so far
            "tribals_attended"]


# ---------------------------------------------------------------------------
# 1. load the three csv files
# ---------------------------------------------------------------------------
def load(name, columns_needed):
    # Read one csv file from `folder` and make it safe to use.
    #
    # Keeps only the US show, adds an empty column for any column in `columns_needed` that the file is
    # missing (so the code does not crash on missing data), and makes `season` and `day` numeric.
    #
    # Args:
    # name: file name without ".csv", e.g. "castaways".
    # columns_needed: columns the rest of the code relies on.
    # Returns:
    # pandas DataFrame with a numeric `season` column and no rows lacking a season.
    #
    df = pd.read_csv(folder + name + ".csv")
    # keep only the US show
    if "version" in df.columns:
        df = df[df.version == "US"]
    # missing column -> add an empty one instead of crashing
    for col in columns_needed:
        if col not in df.columns:
            df[col] = np.nan
    df["season"] = pd.to_numeric(df.season, errors="coerce")
    df["day"] = pd.to_numeric(df.day, errors="coerce")
    return df.dropna(subset=["season"])


castaways = load("castaways", ["castaway_id", "castaway", "age", "day", "winner"])
vote_history = load("vote_history", ["castaway_id", "castaway", "vote_id", "voted_out_id", "order", "vote_order"])
advantage_movement = load("advantage_movement", ["castaway_id", "event"])
# first season each player appeared in
first_season = castaways.groupby("castaway_id").season.min()


# ---------------------------------------------------------------------------
# 2. one row per player per tribal council (only uses information from BEFORE that tribal)
# ---------------------------------------------------------------------------
def days_before(days, player, day):
    # Count how many events in `days[player]` happened strictly before `day`.
    #
    # `days` maps a player id to a list of days (e.g. the days they found an idol).
    # The strict "<" means an event on the same day as a tribal council is not yet counted.
    #
    return sum(1 for d in days.get(player, []) if d < day)


def build_panel():
    # Turn the three tables into one table: a row for every player at every tribal council.
    #
    # For each season we walk through the tribal councils in order while keeping running counts (tribals
    # attended, votes received, times voting with the majority). Right BEFORE each vote we record one row per
    # remaining player, then we update the counts with that vote's result. The model therefore never sees
    # the future. After the last known tribal council we add one extra set of rows (`snapshot=True`): the
    # state of the game right now, which is what we predict from.
    #
    # Returns:
    # DataFrame with columns season, tribal, snapshot, name, the traits in `features`,
    # players_left, win (did this player eventually win?) and complete (does the season have a winner?).
    #
    rows = []
    for season in sorted(castaways.season.unique()):
        cast = castaways[castaways.season == season].drop_duplicates("castaway_id")
        votes = vote_history[vote_history.season == season]
        adv = advantage_movement[advantage_movement.season == season]

        # for each player: the list of days they found / received / played an idol or advantage
        event = adv.event.astype(str).str.lower()
        found = adv[event.str.startswith("found")].groupby("castaway_id").day.agg(list).to_dict()
        received = adv[event.str.startswith(("received", "recieved"))].groupby("castaway_id").day.agg(list).to_dict()
        played = adv[event.str.startswith("played")].groupby("castaway_id").day.agg(list).to_dict()

        # simple lookups for this season
        ids = list(cast.castaway_id)
        names = dict(zip(cast.castaway_id, cast.castaway))
        ages = dict(zip(cast.castaway_id, cast.age))
        # last day the player was in the game
        left_on_day = dict(zip(cast.castaway_id, cast.day.fillna(999)))
        winners = set(cast.castaway_id[cast.winner.astype(str).str.lower() == "true"])

        # running scoreboards, all start at zero
        # tribal councils attended
        attended = dict.fromkeys(ids, 0)
        # votes received
        votes_against = dict.fromkeys(ids, 0)
        # times you voted for the person who went home
        right_votes = dict.fromkeys(ids, 0)
        # players already voted out
        gone = set()

        def add_rows(day, number, is_snapshot):
            # Record one row for every player still in the game on `day`.
            alive = [p for p in ids if p not in gone and left_on_day[p] >= day]
            for p in alive:
                n = attended[p]
                f, r, pl = days_before(found, p, day), days_before(received, p, day), days_before(played, p, day)
                rows.append({
                    "season": season, "tribal": number, "snapshot": is_snapshot, "name": names[p],
                    "age": ages[p], "returnee": int(season > first_season[p]),
                    "votes_against_rate": votes_against[p] / max(n, 1),
                    # +1/+2 pulls new players toward 50%
                    "majority_rate": (right_votes[p] + 1) / (n + 2),
                    "idols_found": f, "adv_played": pl, "adv_held": max(f + r - pl, 0),
                    "tribals_attended": n, "players_left": len(alive),
                    "win": p in winners, "complete": len(winners) > 0})

        number = 0
        last_day = -1
        for order in sorted(votes.order.dropna().unique()):
            # first-round votes only (one row per voter)
            v = votes[votes.order == order].sort_values("vote_order").drop_duplicates("castaway_id")
            v = v[v.castaway_id.isin(ids)]
            boot = v.voted_out_id.dropna()
            if boot.empty or boot.iloc[0] not in ids:
                # no elimination at this order number
                continue
            boot_id = boot.iloc[0]
            day = v.day.min()
            if pd.isna(day):
                # blank day: fake an increasing one
                day = last_day + 3
            last_day = day
            number += 1

            # snapshot BEFORE the vote result
            add_rows(day, number, False)

            # now update the running counts
            for voter, target in zip(v.castaway_id, v.vote_id):
                if target in votes_against:
                    votes_against[target] += 1
                right_votes[voter] += int(target == boot_id)
            for p in set(v.castaway_id) | {boot_id}:
                attended[p] += 1
            gone.add(boot_id)

        # state after the last known tribal council
        add_rows(last_day + 0.5, number + 1, True)
    return pd.DataFrame(rows)


panel = build_panel()
panel["age"] = panel.age.fillna(panel.age.median()).fillna(0)
# standardize every trait (average 0, spread 1) so the weights are comparable
panel[features] = (panel[features] - panel[features].mean()) / (panel[features].std() + 1e-9)
# seasons with a known winner
seasons = sorted(panel[panel.complete].season.unique())


# ---------------------------------------------------------------------------
# 3. the model: softmax choice model fitted by regularized maximum likelihood
# ---------------------------------------------------------------------------
def chances(score):
    # Softmax: turn a list of scores into win chances that add up to 100%.
    #
    # Subtracting the largest score first does not change the answer; it only prevents numerical overflow.
    #
    e = np.exp(score - score.max())
    return e / e.sum()


def fit(df, penalty):
    # Learn the trait weights from past seasons.
    #
    # Each (season, tribal council) is one "who will win?" question whose contestants are the players still
    # in the game. We search (with scipy's `minimize`) for the weights that make the real winners look as
    # likely as possible, while the ridge penalty discourages large weights.
    #
    # loss(w) = - sum over questions of log P(actual winner)  +  penalty * |w|^2 / 2
    #
    # Args:
    # df: rows from `panel` (finished seasons only).
    # penalty: ridge penalty (bigger = smaller weights = simpler model).
    # Returns:
    # w: the fitted weight for each trait in `features`.
    # info: the Fisher information matrix (curvature of the loss at the best weights). Its inverse
    # approximates the covariance of the weights, which gives margins of error.
    #
    df = df.sort_values(["season", "tribal"])
    x = df[features].values
    won = df.win.values.astype(float)
    # same number for everyone in the same question
    group = df.groupby(["season", "tribal"]).ngroup().values
    # row where each question begins
    starts = np.r_[0, np.where(np.diff(group) != 0)[0] + 1]

    def win_chances(w):
        # softmax inside every question at once
        score = x @ w
        e = np.exp(score - np.maximum.reduceat(score, starts)[group])
        return e / np.add.reduceat(e, starts)[group]

    def loss(w):
        # negative log-likelihood + ridge penalty, and its gradient (slope) so minimize can walk downhill
        p = win_chances(w)
        return -(np.log(p) * won).sum() + penalty * w @ w / 2, x.T @ (p - won) + penalty * w

    # start at all-zero weights
    w = minimize(loss, np.zeros(len(features)), jac=True).x
    p = win_chances(w)
    xp = x * p[:, None]
    v = np.add.reduceat(xp, starts, axis=0)
    # Fisher information (+ penalty)
    info = xp.T @ x - v.T @ v + penalty * np.eye(len(features))
    return w, info


# ---------------------------------------------------------------------------
# 4. things you can run
# ---------------------------------------------------------------------------
def make_table(season, after=None):
    # Compute (and log) win probabilities for one season.
    #
    # The model is trained on every OTHER finished season, so a season is never used to predict itself.
    # Uncertainty: we draw 2000 plausible weight vectors from a Gaussian centred on the fitted weights with
    # covariance = inverse Fisher information, compute win chances for each, and report the 5th and 95th
    # percentiles.
    #
    # Args:
    # season: season number.
    # after: None = predict from the latest state of the game. A number k = replay the season as it
    # was after k tribal councils (a fair test on a finished season).
    # Returns:
    # (table, number of tribal councils so far, prediction log) or (None, None, None) if no data.
    #
    rows = panel[panel.season == season]
    group = rows[rows.snapshot] if after is None else rows[rows.tribal == after + 1]
    if len(group) == 0:
        return None, None, None
    w, info = fit(panel[panel.complete & (panel.season != season)], penalty)
    x = group[features].values
    # 2000 plausible weight sets
    draws = np.random.multivariate_normal(w, np.linalg.inv(info), 2000)
    scores = x @ draws.T
    p = np.exp(scores - scores.max(0))
    # win chances under each weight set
    p /= p.sum(0)
    table = pd.DataFrame({"player": group.name.values, "chance": chances(x @ w),
                          "low": np.percentile(p, 5, axis=1), "high": np.percentile(p, 95, axis=1)})
    table = table.sort_values("chance", ascending=False)
    tribals = int(group.tribal.iloc[0]) - 1

    # remember every prediction for the trend plot
    try:
        log = pd.read_csv("predictions_log.csv")
    except FileNotFoundError:
        log = pd.DataFrame()
    new = table.assign(season=season, after_tribal=tribals)
    log = pd.concat([log, new]).drop_duplicates(["season", "after_tribal", "player"], keep="last")
    log.to_csv("predictions_log.csv", index=False)
    return table, tribals, log


def predict(season, after=None):
    # Print the win-probability table for a season and plot it.
    #
    # Left plot: win chance per player with the 5%-95% range. Right plot: how the top 8 players' chances
    # have moved from one prediction to the next (needs predictions at 2+ different tribal councils; run
    # `replay` to create them for a finished season).
    #
    # Args:
    # season: season number (e.g. 46).
    # after: optional - replay the season as of this many tribal councils.
    #
    table, tribals, log = make_table(season, after)
    if table is None:
        print("No data for that season / tribal number.")
        return
    print(f"\nSeason {season} after {tribals} tribal councils, {len(table)} players left\n")
    print(table.round(3).to_string(index=False))
    print("\nchance = win chance | low/high = 5%-95% uncertainty range")
    if tribals == 0 or table.chance.std() < 0.002:
        print("NOTE: everyone is ~equal because this season has no votes (or ages) in your files yet.")

    r = table.sort_values("chance")
    y = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.4 * len(r) + 3))
    axes[0].barh(y, r.chance, alpha=0.7)
    axes[0].errorbar(r.chance, y, xerr=[(r.chance - r.low).clip(0), (r.high - r.chance).clip(0)],
                     fmt="none", c="k", capsize=3)
    axes[0].axvline(1 / len(r), ls="--", c="grey")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(r.player)
    axes[0].set_title("Chance to win (bars = 5%-95% range, dashed = equal chance)")
    trend = log[log.season == season]
    if trend.after_tribal.nunique() >= 2:
        for name in r.player.tail(8):
            line = trend[trend.player == name].sort_values("after_tribal")
            axes[1].plot(line.after_tribal, line.chance, marker="o", label=name)
        axes[1].set_xlabel("after tribal council #")
        axes[1].set_ylabel("chance to win")
        axes[1].set_title("Player movement")
        axes[1].legend(fontsize=8)
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "The trend appears after you have run predict\nfor 2 or more different episodes.\n"
                     "(For a past season run replay(46).)", ha="center", va="center")
    plt.suptitle(f"Season {season} after {tribals} tribal councils")
    plt.tight_layout()
    plt.show()


def replay(season):
    # Predict a finished season after every tribal council (saving each to the log) so the trend plot is full.
    last = int(panel[(panel.season == season) & panel.snapshot].tribal.iloc[0]) - 1
    for k in range(last):
        make_table(season, k)
    predict(season)


def alliances(season):
    # Plot who voted with whom (these plots do not feed the model).
    #
    # Figure 1: for every pair of players, how often they voted for the same person.
    # Figure 2: one small map per tribal council. Yellow = voted for the same person, purple = voted for
    # different people, grey = not both voting. Players are ordered so allies sit next to each other.
    #
    votes = vote_history[vote_history.season == season]
    if votes.order.dropna().empty:
        print("No votes for that season in your files.")
        return
    names = dict(zip(votes.castaway_id, votes.castaway))
    players = sorted(set(votes.castaway_id.dropna()))
    where = {p: i for i, p in enumerate(players)}
    n = len(players)
    # times voted the same / times both voted
    together, both_there = np.zeros((n, n)), np.zeros((n, n))
    grids, titles = [], []
    for order in sorted(votes.order.dropna().unique()):
        v = votes[votes.order == order].dropna(subset=["castaway_id", "vote_id"])
        v = v.sort_values("vote_order").drop_duplicates("castaway_id")
        grid = np.full((n, n), np.nan)
        for p in v.itertuples():
            for q in v.itertuples():
                if p.castaway_id != q.castaway_id:
                    i, j = where[p.castaway_id], where[q.castaway_id]
                    grid[i, j] = float(p.vote_id == q.vote_id)
                    together[i, j] += grid[i, j]
                    both_there[i, j] += 1
        grids.append(grid)
        titles.append(f"Tribal {len(grids)}: {names.get(v.voted_out_id.iloc[0], '?') if len(v) else '?'} out")
    rate = together / np.maximum(both_there, 1)

    # greedy ordering: put people who vote together next to each other
    order_list = [int(rate.sum(1).argmax())]
    while len(order_list) < n:
        left = [i for i in range(n) if i not in order_list]
        order_list.append(max(left, key=lambda i: rate[order_list[-1], i]))
    labels = [names.get(players[i], players[i]) for i in order_list]
    shuffle = np.ix_(order_list, order_list)

    plt.figure(figsize=(max(6, n * 0.5), max(5, n * 0.45)))
    plt.imshow(rate[shuffle], cmap="viridis", vmin=0, vmax=1)
    plt.xticks(range(n), labels, rotation=90)
    plt.yticks(range(n), labels)
    plt.colorbar(shrink=0.7)
    plt.title(f"Season {season}: how often two players voted for the same person")
    plt.tight_layout()
    plt.show()

    cols = min(5, len(grids))
    rows_ = int(np.ceil(len(grids) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(cols * 3.2, rows_ * 3.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#dddddd")
    for k, grid in enumerate(grids):
        ax = axes.ravel()[k]
        ax.axis("on")
        ax.imshow(np.ma.masked_invalid(grid[shuffle]), cmap=cmap, vmin=0, vmax=1)
        ax.set_title(titles[k], fontsize=8)
        ax.set_xticks([])
        ax.set_yticks(range(n) if k % cols == 0 else [])
        ax.set_yticklabels(labels if k % cols == 0 else [], fontsize=5)
    plt.suptitle(f"Season {season}: who voted with who")
    plt.tight_layout()
    plt.show()


def show_weights():
    # Print and plot the learned weights, their margins of error and the ratio.
    #
    # weight > 0: the trait goes with winning. +/- is the 95% margin of error (from the Fisher information).
    # ratio = |weight| / margin. A big ratio means the weight is clearly different from zero; a ratio near 1
    # means it could easily be zero.
    w, info = fit(panel[panel.complete], penalty)
    error = 1.96 * np.sqrt(np.diag(np.linalg.inv(info)))
    table = pd.DataFrame({"trait": features, "weight": w, "+/-": error, "ratio": np.abs(w) / error})
    print("\nWHAT HELPS YOU WIN (+ = good)\n", table.round(3).to_string(index=False))
    table = table.sort_values("weight")
    plt.figure(figsize=(11, 5))
    plt.barh(table.trait, table.weight, xerr=table["+/-"], capsize=2,
             color=np.where(table.weight > 0, "tab:blue", "tab:red"))
    plt.axvline(0, c="k", lw=0.8)
    # write the numbers in a column at the right of the plot
    right = (table.weight + table["+/-"]).max() + 0.15
    for y, (wt, err, ratio) in enumerate(zip(table.weight, table["+/-"], table.ratio)):
        plt.text(right, y, f"{wt:+.2f} +/- {err:.2f}   ratio {ratio:.1f}", va="center", fontsize=10)
    plt.xlim(table.weight.min() - 0.5, right + 1.6)
    plt.title("Weight of each trait")
    plt.tight_layout()
    plt.show()


def tune():
    # Choose the ridge penalty by leave-one-season-out cross-validation.
    #
    # For every finished season: train on all the OTHER seasons, then predict that season at the moments
    # when 12, 8 and 5 players were left. Repeat for each candidate penalty and report
    # * log-loss: -log(probability given to the real winner), averaged. Lower is better; punishes confident mistakes.
    # * accuracy: how often the top-ranked player really won.
    # Returns the penalty with the lowest log-loss. (The same test picks the penalty and reports accuracy, so
    # the reported numbers are slightly optimistic.)
    #
    best = None
    chance_loss, chance_hits = [], []
    for pen in (1, 10, 100, 1000):
        losses, hits = [], []
        for season in seasons:
            w, _ = fit(panel[panel.complete & (panel.season != season)], pen)
            for left in (12, 8, 5):
                rows = panel[(panel.season == season) & ~panel.snapshot & (panel.players_left == left)]
                if rows.empty:
                    continue
                group = rows[rows.tribal == rows.tribal.min()]
                p = chances(group[features].values @ w)
                winner = int(np.argmax(group.win.values))
                losses.append(-np.log(max(p[winner], 1e-6)))
                hits.append(int(np.argmax(p) == winner))
                # what a random guess would score
                chance_loss.append(np.log(len(group)))
                chance_hits.append(1 / len(group))
        print(f"penalty {pen:<5} log-loss {np.mean(losses):.3f}   picked the winner {np.mean(hits):.1%}")
        if best is None or np.mean(losses) < best[1]:
            best = (pen, np.mean(losses))
    print(f"random guess   log-loss {np.mean(chance_loss):.3f}   picked the winner {np.mean(chance_hits):.1%}")
    print(f"-> best penalty = {best[0]}")
    return best[0]


# ---------------------------------------------------------------------------
# 5. CHOOSE WHAT TO RUN (put a # in front of lines you don't want, remove it for lines you do)
# ---------------------------------------------------------------------------
# pick the best penalty with leave-one-season-out testing (~4 seconds)
penalty = tune()
# predict season 46 as it looked after 11 tribal councils (a fair test: season 46 is finished, so you can check it)
predict(46, after=10)
# predict(47)                     # the season you are watching: latest state of the game
# replay(46)                      # predictions after every tribal council of a finished season (fills the trend plot)
alliances(46)                   # who-voted-with-whom plots
# what each trait is worth, with margins of error
show_weights()