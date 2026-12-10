# Survivor winner predictor
# Predicts each remaining player's chance of winning a season of Survivor (US).
#
# How it works: every player gets a score from their traits (weight times trait, added up).
# Softmax turns everyone's scores into win chances that add up to 100%.
# The weights are learned from past seasons. A ridge penalty keeps them small so the model
# doesn't just memorize the few winners we have.
#
# Data: castaways.csv, vote_history.csv and advantage_movement.csv go in the same folder as
# this file (see DATA.md).
#
# To run: open in Spyder, pick what you want at the bottom, and run the whole file.
# Plots show on screen but aren't saved. predictions_log.csv keeps every prediction for the trend plot.
#
# Sections: 1 load the data, 2 build the table, 3 the model, 4 functions to run, 5 what to run

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# folder with the csv files ("" means the same folder as this file)
folder = ""
# ridge penalty, bigger means a simpler model. tune() picks the best one below
penalty = 10

# the 8 traits the model uses. they get standardized later so the weights are comparable
features = ["age", "returnee",
            # how targeted you are, and whether you vote with the majority
            "votes_against_rate", "majority_rate",
            # idols and advantages
            "idols_found", "adv_played", "adv_held",
            # how many tribals you've been to
            "tribals_attended"]


# 1. load the data
def load(name, columns_needed):
    # read one csv, keep the US show, and add an empty column if one is missing so nothing crashes
    df = pd.read_csv(folder + name + ".csv")
    if "version" in df.columns:
        df = df[df.version == "US"]
    for col in columns_needed:
        if col not in df.columns:
            df[col] = np.nan
    df["season"] = pd.to_numeric(df.season, errors="coerce")
    df["day"] = pd.to_numeric(df.day, errors="coerce")
    return df.dropna(subset=["season"])


castaways = load("castaways", ["castaway_id", "castaway", "age", "day", "winner"])
vote_history = load("vote_history", ["castaway_id", "castaway", "vote_id", "voted_out_id", "order", "vote_order"])
advantage_movement = load("advantage_movement", ["castaway_id", "event"])
# first season each player was on, used to spot returnees
first_season = castaways.groupby("castaway_id").season.min()


# 2. build one row per player per tribal council
def days_before(days, player, day):
    # how many of this player's events happened before this day
    return sum(1 for d in days.get(player, []) if d < day)


def build_panel():
    # goes through each season one tribal at a time, keeping running counts.
    # right before each vote we write a row for everyone still in the game,
    # then update the counts with that vote. this way the model never sees the future.
    # the last set of rows (snapshot) is the game as it stands now, which is what we predict from
    rows = []
    for season in sorted(castaways.season.unique()):
        cast = castaways[castaways.season == season].drop_duplicates("castaway_id")
        votes = vote_history[vote_history.season == season]
        adv = advantage_movement[advantage_movement.season == season]

        # the days each player found, received and played an idol or advantage
        event = adv.event.astype(str).str.lower()
        found = adv[event.str.startswith("found")].groupby("castaway_id").day.agg(list).to_dict()
        received = adv[event.str.startswith(("received", "recieved"))].groupby("castaway_id").day.agg(list).to_dict()
        played = adv[event.str.startswith("played")].groupby("castaway_id").day.agg(list).to_dict()

        ids = list(cast.castaway_id)
        names = dict(zip(cast.castaway_id, cast.castaway))
        ages = dict(zip(cast.castaway_id, cast.age))
        # the last day each player was in the game
        left_on_day = dict(zip(cast.castaway_id, cast.day.fillna(999)))
        winners = set(cast.castaway_id[cast.winner.astype(str).str.lower() == "true"])

        # running counts, everyone starts at zero
        attended = dict.fromkeys(ids, 0)
        votes_against = dict.fromkeys(ids, 0)
        # times you voted for the person who got voted out
        right_votes = dict.fromkeys(ids, 0)
        gone = set()

        def add_rows(day, number, is_snapshot):
            # one row for everyone still in the game on this day
            alive = [p for p in ids if p not in gone and left_on_day[p] >= day]
            for p in alive:
                n = attended[p]
                f, r, pl = days_before(found, p, day), days_before(received, p, day), days_before(played, p, day)
                rows.append({
                    "season": season, "tribal": number, "snapshot": is_snapshot, "name": names[p],
                    "age": ages[p], "returnee": int(season > first_season[p]),
                    "votes_against_rate": votes_against[p] / max(n, 1),
                    # the +1 and +2 pull new players toward 50%
                    "majority_rate": (right_votes[p] + 1) / (n + 2),
                    "idols_found": f, "adv_played": pl, "adv_held": max(f + r - pl, 0),
                    "tribals_attended": n, "players_left": len(alive),
                    "win": p in winners, "complete": len(winners) > 0})

        number = 0
        last_day = -1
        for order in sorted(votes.order.dropna().unique()):
            # first round of votes only, one per voter
            v = votes[votes.order == order].sort_values("vote_order").drop_duplicates("castaway_id")
            v = v[v.castaway_id.isin(ids)]
            boot = v.voted_out_id.dropna()
            if boot.empty or boot.iloc[0] not in ids:
                # nobody went home at this one
                continue
            boot_id = boot.iloc[0]
            day = v.day.min()
            if pd.isna(day):
                # no day listed, so make one up that keeps going up
                day = last_day + 3
            last_day = day
            number += 1

            # rows before the result of the vote
            add_rows(day, number, False)

            # now update the counts
            for voter, target in zip(v.castaway_id, v.vote_id):
                if target in votes_against:
                    votes_against[target] += 1
                right_votes[voter] += int(target == boot_id)
            for p in set(v.castaway_id) | {boot_id}:
                attended[p] += 1
            gone.add(boot_id)

        # the game after the last tribal we know about
        add_rows(last_day + 0.5, number + 1, True)
    return pd.DataFrame(rows)


panel = build_panel()
panel["age"] = panel.age.fillna(panel.age.median()).fillna(0)
# standardize each trait (average 0, spread 1)
panel[features] = (panel[features] - panel[features].mean()) / (panel[features].std() + 1e-9)
# only seasons that have a winner can be used for training
seasons = sorted(panel[panel.complete].season.unique())


# 3. the model
def chances(score):
    # softmax: scores in, win chances out (they add up to 100%).
    # subtracting the biggest score doesn't change the answer, it just avoids huge numbers
    e = np.exp(score - score.max())
    return e / e.sum()


def fit(df, penalty):
    # finds the weights that give the real winners the highest chances, with the ridge penalty
    # keeping the weights small. returns the weights and the Fisher information,
    # which we use later for the margins of error
    df = df.sort_values(["season", "tribal"])
    x = df[features].values
    won = df.win.values.astype(float)
    # each season and tribal is one "who wins?" question
    group = df.groupby(["season", "tribal"]).ngroup().values
    starts = np.r_[0, np.where(np.diff(group) != 0)[0] + 1]

    def win_chances(w):
        # softmax inside every question at once
        score = x @ w
        e = np.exp(score - np.maximum.reduceat(score, starts)[group])
        return e / np.add.reduceat(e, starts)[group]

    def loss(w):
        # how badly the weights predict the winners, plus the ridge penalty.
        # also returns the slope so minimize knows which way is downhill
        p = win_chances(w)
        return -(np.log(p) * won).sum() + penalty * w @ w / 2, x.T @ (p - won) + penalty * w

    # start with all the weights at zero
    w = minimize(loss, np.zeros(len(features)), jac=True).x
    p = win_chances(w)
    xp = x * p[:, None]
    v = np.add.reduceat(xp, starts, axis=0)
    # Fisher information, plus the penalty
    info = xp.T @ x - v.T @ v + penalty * np.eye(len(features))
    return w, info


# 4. things you can run
def make_table(season, after=None):
    # win chances for one season, trained on every other finished season.
    # after=None uses the game as it stands now, after=k uses the game after k tribals.
    # for the ranges we draw 2000 possible sets of weights, work out the chances for each,
    # and take the 5th and 95th percentiles
    rows = panel[panel.season == season]
    group = rows[rows.snapshot] if after is None else rows[rows.tribal == after + 1]
    if len(group) == 0:
        return None, None, None
    w, info = fit(panel[panel.complete & (panel.season != season)], penalty)
    x = group[features].values
    draws = np.random.multivariate_normal(w, np.linalg.inv(info), 2000)
    scores = x @ draws.T
    p = np.exp(scores - scores.max(0))
    p /= p.sum(0)
    table = pd.DataFrame({"player": group.name.values, "chance": chances(x @ w),
                          "low": np.percentile(p, 5, axis=1), "high": np.percentile(p, 95, axis=1)})
    table = table.sort_values("chance", ascending=False)
    tribals = int(group.tribal.iloc[0]) - 1

    # save every prediction so the trend plot can use them
    try:
        log = pd.read_csv("predictions_log.csv")
    except FileNotFoundError:
        log = pd.DataFrame()
    new = table.assign(season=season, after_tribal=tribals)
    log = pd.concat([log, new]).drop_duplicates(["season", "after_tribal", "player"], keep="last")
    log.to_csv("predictions_log.csv", index=False)
    return table, tribals, log


def predict(season, after=None):
    # prints the win chances and plots them. the left plot has the chances with their ranges,
    # the right plot shows how they've moved (needs predictions at 2 or more tribals)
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
    # predicts a finished season after every tribal so the trend plot fills in
    last = int(panel[(panel.season == season) & panel.snapshot].tribal.iloc[0]) - 1
    for k in range(last):
        make_table(season, k)
    predict(season)


def alliances(season):
    # who voted with who. this doesn't feed the model, it's just for looking at.
    # first plot: how often each pair voted for the same person.
    # second plot: one small grid per tribal (yellow = same vote, purple = different, grey = not both voting)
    votes = vote_history[vote_history.season == season]
    if votes.order.dropna().empty:
        print("No votes for that season in your files.")
        return
    names = dict(zip(votes.castaway_id, votes.castaway))
    players = sorted(set(votes.castaway_id.dropna()))
    where = {p: i for i, p in enumerate(players)}
    n = len(players)
    # how many times each pair voted the same, and how many times they both voted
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

    # put people who vote together next to each other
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
    # prints and plots the weight for each trait with its margin of error.
    # a positive weight means the trait goes with winning.
    # ratio is the weight divided by the margin, so a big ratio means it's clearly not zero
    w, info = fit(panel[panel.complete], penalty)
    error = 1.96 * np.sqrt(np.diag(np.linalg.inv(info)))
    table = pd.DataFrame({"trait": features, "weight": w, "+/-": error, "ratio": np.abs(w) / error})
    print("\nWHAT HELPS YOU WIN (+ = good)\n", table.round(3).to_string(index=False))
    table = table.sort_values("weight")
    plt.figure(figsize=(11, 5))
    plt.barh(table.trait, table.weight, xerr=table["+/-"], capsize=2,
             color=np.where(table.weight > 0, "tab:blue", "tab:red"))
    plt.axvline(0, c="k", lw=0.8)
    # numbers go in a column on the right
    right = (table.weight + table["+/-"]).max() + 0.15
    for y, (wt, err, ratio) in enumerate(zip(table.weight, table["+/-"], table.ratio)):
        plt.text(right, y, f"{wt:+.2f} +/- {err:.2f}   ratio {ratio:.1f}", va="center", fontsize=10)
    plt.xlim(table.weight.min() - 0.5, right + 1.6)
    plt.title("Weight of each trait")
    plt.tight_layout()
    plt.show()


def get_players(season, after=None):
    # the players still in the game, best chance first, plus the weights from the other seasons.
    # after=None is the game as it stands now, after=k is the game after k tribals
    rows = panel[panel.season == season]
    group = rows[rows.snapshot] if after is None else rows[rows.tribal == after + 1]
    if len(group) == 0:
        return None, None, None, None
    w, _ = fit(panel[panel.complete & (panel.season != season)], penalty)
    chance = chances(group[features].values @ w)
    order = np.argsort(-chance)
    return group.iloc[order], w, chance[order], int(group.tribal.iloc[0]) - 1


def draw_grid(numbers, names, labels, limit, title, note, extra=None):
    # a colored grid with the number written in every cell. blue is positive, red is negative.
    # extra is optional columns of text on the right, each one is (heading, list of text)
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(names) + 2.8))
    ax.imshow(numbers, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(numbers.shape[0]):
        for j in range(numbers.shape[1]):
            v = numbers[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(v) > 0.65 * limit else "black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.tick_params(length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)
    # white lines between the cells
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    if extra:
        x = len(labels) + 0.4
        for heading, text in extra:
            ax.text(x, -0.8, heading, ha="center", va="bottom", fontsize=10)
            for i, t in enumerate(text):
                ax.text(x, i, t, ha="center", va="center", fontsize=11, fontweight="bold")
            x += 1.1
        ax.set_xlim(-0.5, x - 0.3)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.text(0.02, 0.02, note, fontsize=9, color="dimgray")
    plt.tight_layout(rect=(0, 0.1, 1, 0.95))


def show_contributions(season, after=None):
    # what each trait added to each remaining player's score (weight times trait).
    # a row adds up to the player's score, and the scores turn into the win chances on the right
    group, w, chance, tribals = get_players(season, after)
    if group is None:
        print("No data for that season / tribal number.")
        return
    x = group[features].values
    labels = [f.replace("_", "\n") for f in features]
    draw_grid(x * w, group.name.values, labels, 1.5,
              f"Season {season} after {tribals} tribal councils: what each trait added to each player's score",
              "each cell = weight x the player's standardized trait. blue helps, red hurts, white is about average.\n"
              "score = the row added up. win chance = e^score divided by the total of e^score for everyone left.\n"
              "the weights were fit on the other seasons.",
              extra=[("score", [f"{s:+.2f}" for s in x @ w]), ("win\nchance", [f"{c:.0%}" for c in chance])])
    plt.show()


def show_traits(season, after=None):
    # each remaining player's standardized trait values. 0 is the average player, +1 is one step above.
    # the weight is under each trait name, and weight times trait gives the cells in show_contributions
    group, w, chance, tribals = get_players(season, after)
    if group is None:
        print("No data for that season / tribal number.")
        return
    labels = [f.replace("_", "\n") + f"\n(weight {wt:+.2f})" for f, wt in zip(features, w)]
    draw_grid(group[features].values, group.name.values, labels, 2,
              f"Season {season} after {tribals} tribal councils: each player's traits, standardized",
              "0 = the average player. blue = above average, red = below average (the color stops at +/-2).\n"
              "multiply a trait by its weight to get what it adds to the score (see show_contributions).",
              extra=[("win\nchance", [f"{c:.0%}" for c in chance])])
    plt.show()


def tune():
    # picks the penalty by leaving one season out at a time: train on the rest, then predict
    # the hidden season when 12, 8 and 5 players were left.
    # log-loss is -log(chance given to the real winner), so lower is better.
    # accuracy is how often the top pick won.
    # (the same test picks the penalty and reports accuracy, so the accuracy is a little optimistic)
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
                # what a random guess would get
                chance_loss.append(np.log(len(group)))
                chance_hits.append(1 / len(group))
        print(f"penalty {pen:<5} log-loss {np.mean(losses):.3f}   picked the winner {np.mean(hits):.1%}")
        if best is None or np.mean(losses) < best[1]:
            best = (pen, np.mean(losses))
    print(f"random guess   log-loss {np.mean(chance_loss):.3f}   picked the winner {np.mean(chance_hits):.1%}")
    print(f"-> best penalty = {best[0]}")
    return best[0]


# 5. what to run. put a # in front of any line you don't want
# find the best penalty (takes a few seconds)
penalty = tune()
# season 46 as it looked after 11 tribals. it's finished, so we can check how it did
predict(46, after=11)
# for the season you're watching now, use predict(47)
# predict(47)
# predicts after every tribal of a finished season, fills in the trend plot
# replay(46)
# who voted with who
alliances(46)
# what each trait is worth, with margins of error
show_weights()
# what each trait added to each player's score, then the standardized trait values behind it
show_contributions(46, after=11)
show_traits(46, after=11)