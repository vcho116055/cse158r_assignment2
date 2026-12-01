# %% [markdown]
# # Who Picks What? Personalized Next-Pick Recommendation for Professional League of Legends Drafts
#
# **CSE 158/258 — Assignment 2**
#
# In every professional League of Legends game, two teams take turns banning and picking champions (the *draft*) before the game starts. Analysts and coaches spend hours on draft prep: *"If we ban Azir, what will they first-pick? If they lock in Rumble, what's their next pick?"*
#
# We frame this as a **personalized, sequential recommendation problem**: given the state of a draft (what's been banned and picked, which team is drafting, who is on that team, what the current meta is), **rank all champions by how likely the drafting team is to pick each one next.**
#
# **Roadmap (matches the 5 graded sections)**
# 1. Predictive task, evaluation & baselines
# 2. Data: collection, processing, exploratory analysis
# 3. Modeling
# 4. Evaluation (+ a side study: can the draft predict who wins?)
# 5. Related work

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
RNG = np.random.default_rng(158)

# %% [markdown]
# ## 1. Predictive task
#
# **Task.** For each pick in a professional draft, predict the champion that is picked.
#
# * **Input (the "query")**: everything a coach knows at that moment — champions already banned/picked in this game, champions used earlier in the same series (Fearless Draft, see §2), which team is picking and at which of the 10 pick slots, the five players on each team and which roles are still unfilled, and the date (meta).
# * **Output**: a ranking over all *legal* champions (not banned, not picked, not used earlier in the series).
# * **Personalization**: the "user" is the drafting team and its players. Pro players have small champion pools, so knowing *who* is drafting should help a lot.
#
# **Evaluation.** Exactly one champion is correct per query, so we use ranking metrics:
# * **Hit@k** (k = 1, 5, 10): is the true pick in the top-k? Hit@5/10 matches how a coach would use this ("what are their likely 5 options?").
# * **MRR** (mean reciprocal rank): rewards ranking the true pick high, using the full ranking.
#
# **Baselines.** Random (legal) champion; global popularity; recent-meta popularity; role-aware meta popularity; the drafting players' personal champion pools; co-occurrence (synergy/counter) statistics; a BPR latent-factor model (player × champion). Our final models combine these signals in a learned ranker.
#
# **Validity.** We use a strict **temporal split** (train on the past, test on the future), and every feature is computed **causally** (only from games played *before* the game being predicted). The test period includes the 2026 World Championship, so it tests generalization to new patches/meta.

# %% [markdown]
# ## 2. Data: collection, processing & exploratory analysis
#
# **Source.** [Oracle's Elixir](https://oracleselixir.com/) publishes free yearly CSVs of professional LoL games (collected from Riot's official esports match data and league websites). Each game has 12 rows: 10 player rows (player, team, role, champion, stats) and 2 team rows (side, 5 bans, 5 picks **in draft order**, result, patch, league, date).
#
# We use the **2025** and **2026** files (2026 runs through 29 Nov 2026, i.e. through Worlds 2026). The data was downloaded from the public Oracle's Elixir Google Drive into `data/`.

# %%
COLS = ["gameid", "datacompleteness", "league", "date", "game", "patch", "side", "position",
        "playername", "playerid", "teamname", "teamid", "firstPick", "champion",
        "ban1", "ban2", "ban3", "ban4", "ban5", "pick1", "pick2", "pick3", "pick4", "pick5", "result"]
raw = pd.concat([pd.read_csv(f"data/{y}.csv", usecols=COLS, low_memory=False) for y in (2025, 2026)],
                ignore_index=True)
raw["date"] = pd.to_datetime(raw["date"])
print(f"{len(raw):,} rows, {raw.gameid.nunique():,} games, {raw.league.nunique()} leagues")
raw[raw.position == "team"].head(2)[["gameid", "league", "date", "patch", "side", "teamname", "firstPick",
                                     "ban1", "ban2", "ban3", "pick1", "pick2", "pick3", "pick4", "pick5", "result"]]

# %% [markdown]
# ### 2.1 Processing: reconstructing the draft sequence
#
# Oracle's Elixir gives each team's 5 picks in order, but not the interleaving between teams. We reconstruct it from the official draft format. Calling the first-picking team **A** and the other team **B**:
#
# | Phase | Order |
# |---|---|
# | Ban phase 1 | 3 bans each |
# | Pick phase 1 | A1, B1, B2, A2, A3, B3 |
# | Ban phase 2 | 2 bans each |
# | Pick phase 2 | B4, A4, A5, B5 |
#
# Two 2025–26 details matter:
# * **First pick is not always blue side.** In 2026 a new "first selection" rule lets a team choose side *or* first pick, so ~30% of 2026 games have red side picking first. We use the `firstPick` column rather than assuming blue.
# * **Fearless Draft.** Champions picked in earlier games of a series are unavailable for both teams for the rest of the series (verified below). We group games into series and remove these champions from the candidate set.
#
# Cleaning: we keep games with 2 team rows + 10 player rows, all 10 picks recorded, picks consistent with the champions players actually played, and a known first-pick team. Each pick is linked to the player who played that champion. Some smaller leagues appear to record picks in *role order* (top→support) rather than draft order; we drop leagues where >15% of drafts are exactly in role order (vs ~4% in major leagues).

# %%
ROLES = ["top", "jng", "mid", "bot", "sup"]
teams = raw[raw.position == "team"]
players = raw[raw.position != "team"].copy()
players["pid"] = players["playerid"].fillna("name:" + players["playername"].astype(str))
teams = teams.assign(tid=teams["teamid"].fillna("name:" + teams["teamname"].astype(str)))

# player rows -> {(gameid, side): {role: (pid, champion)}}
roster = defaultdict(dict)
for r in players.itertuples(index=False):
    roster[(r.gameid, r.side)][r.position] = (r.pid, r.champion)

games = []
for gid, g in teams.groupby("gameid", sort=False):
    if len(g) != 2 or set(g.side) != {"Blue", "Red"}:
        continue
    b, rr = g[g.side == "Blue"].iloc[0], g[g.side == "Red"].iloc[0]
    rec = {"gameid": gid, "league": b.league, "date": b.date, "patch": b.patch, "game": b.game,
           "blue_win": int(b.result)}
    ok = True
    for side, row in (("Blue", b), ("Red", rr)):
        picks = [row[f"pick{i}"] for i in range(1, 6)]
        ros = roster.get((gid, side), {})
        if any(pd.isna(p) for p in picks) or len(ros) != 5 or set(ros) != set(ROLES):
            ok = False; break
        champ_to_role = {c: role for role, (_, c) in ros.items()}
        if set(picks) != set(champ_to_role):
            ok = False; break
        s = side.lower()
        rec[f"{s}_team"], rec[f"{s}_teamname"] = row.tid, row.teamname
        rec[f"{s}_picks"] = picks
        rec[f"{s}_pick_roles"] = [champ_to_role[c] for c in picks]
        rec[f"{s}_roster"] = {role: ros[role][0] for role in ROLES}
        rec[f"{s}_bans"] = [row[f"ban{i}"] for i in range(1, 6)]
    if not ok or pd.isna(b.firstPick):
        continue
    rec["fp_side"] = "blue" if b.firstPick == 1 else "red"
    games.append(rec)
G = pd.DataFrame(games).sort_values("date").reset_index(drop=True)

# Drop leagues whose "draft order" looks like role order
G["role_ordered"] = [(bp == ROLES) or (rp == ROLES) for bp, rp in zip(G.blue_pick_roles, G.red_pick_roles)]
role_rate = G.groupby("league").role_ordered.mean()
bad_leagues = role_rate[role_rate > 0.15].index.tolist()
print("dropping leagues with role-ordered picks:", bad_leagues)
G = G[~G.league.isin(bad_leagues)].reset_index(drop=True)
print(f"clean games: {len(G):,}  ({G.date.min().date()} to {G.date.max().date()}), leagues: {G.league.nunique()}")

# %%
# Series detection: same league + same two teams, consecutive games less than 10 hours apart (and game number not reset to 1)
series_id, last = [], {}
sid = 0
for r in G.itertuples():
    key = (r.league, frozenset((r.blue_team, r.red_team)))
    prev = last.get(key)
    if prev is None or (r.date - prev[1]).total_seconds() > 10 * 3600 or r.game == 1:
        sid += 1
        prev = (sid, r.date)
    last[key] = (prev[0], r.date)
    series_id.append(prev[0])
G["series"] = series_id
G["game_in_series"] = G.groupby("series").cumcount() + 1

# Verify Fearless: fraction of picks in game k>1 that were already picked earlier in the same series
reuse = []
for _, s in G.groupby("series"):
    seen = set()
    for r in s.itertuples():
        picks = set(r.blue_picks) | set(r.red_picks)
        if seen:
            reuse.append(len(picks & seen) / 10)
        seen |= picks
print(f"Champion reuse within a series (games 2+): {np.mean(reuse):.4f}  -> Fearless Draft is effectively universal")

# %% [markdown]
# ### 2.2 Exploratory analysis

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
G.league.value_counts().head(20).plot.bar(ax=axes[0], color="#4C72B0")
axes[0].set_title("Games per league (top 20)"); axes[0].set_ylabel("games")
G.set_index("date").resample("MS").size().plot(ax=axes[1], marker="o", color="#4C72B0")
axes[1].set_title("Games per month"); axes[1].set_ylabel("games")
plt.tight_layout(); plt.show()

# %%
# Champion pick distribution (long tail) and presence
all_picks = pd.Series([c for p in G.blue_picks for c in p] + [c for p in G.red_picks for c in p])
all_bans = pd.Series([c for p in G.blue_bans for c in p] + [c for p in G.red_bans for c in p]).dropna()
pick_rate = all_picks.value_counts() / len(G)
presence = (all_picks.value_counts().add(all_bans.value_counts(), fill_value=0) / len(G)).sort_values(ascending=False)
print(f"{all_picks.nunique()} distinct champions picked; top-10 champions = {pick_rate.head(10).sum()/10:.1%} of all picks")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(np.arange(1, len(pick_rate) + 1), pick_rate.values, color="#4C72B0")
axes[0].set_yscale("log"); axes[0].set_xlabel("champion rank"); axes[0].set_ylabel("picks per game (log)")
axes[0].set_title("Long tail of champion popularity")
presence.head(15)[::-1].plot.barh(ax=axes[1], color="#DD8452")
axes[1].set_title("Highest presence (pick or ban rate per game)")
plt.tight_layout(); plt.show()

# %%
# Meta shift: pick rate of the most-picked champions across 2026 patches
P26 = G[G.date >= "2026-01-01"].copy()
P26["patch_s"] = P26.patch.map(lambda x: f"{float(x):.2f}")
rows = []
for r in P26.itertuples():
    for c in r.blue_picks + r.red_picks:
        rows.append((r.patch_s, c))
pp = pd.DataFrame(rows, columns=["patch", "champ"])
patch_games = P26.groupby("patch_s").size()
keep_patches = patch_games[patch_games >= 150].index
top = pp.champ.value_counts().head(15).index
heat = (pp[pp.patch.isin(keep_patches) & pp.champ.isin(top)]
        .groupby(["champ", "patch"]).size().unstack(fill_value=0) / patch_games[keep_patches])
heat = heat.loc[top]
fig, ax = plt.subplots(figsize=(13, 5))
im = ax.imshow(heat.values, aspect="auto", cmap="viridis")
ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns, rotation=60)
ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
plt.colorbar(im, label="picks per game"); ax.set_title("Meta shift: pick rate by patch (2026, 15 most-picked champions)")
plt.tight_layout(); plt.show()

# %%
# Player champion pools: how concentrated are pros?
pc = defaultdict(lambda: defaultdict(int))
for r in G.itertuples():
    for side in ("blue", "red"):
        ros = getattr(r, f"{side}_roster")
        for c, role in zip(getattr(r, f"{side}_picks"), getattr(r, f"{side}_pick_roles")):
            pc[ros[role]][c] += 1
pool = pd.DataFrame([{"n_games": sum(d.values()), "n_champs": len(d),
                      "top3_share": sum(sorted(d.values(), reverse=True)[:3]) / sum(d.values())}
                     for d in pc.values()])
pool = pool[pool.n_games >= 30]
print(f"Players with 30+ games: {len(pool)}; median distinct champions = {pool.n_champs.median():.0f}, "
      f"median share of games on their top-3 champions = {pool.top3_share.median():.1%}")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(pool.n_champs, bins=30, color="#4C72B0"); axes[0].set_xlabel("distinct champions played")
axes[0].set_title("Champion pool size (players with 30+ games)")
axes[1].hist(pool.top3_share, bins=30, color="#55A868"); axes[1].set_xlabel("share of games on top-3 champions")
axes[1].set_title("Pool concentration")
plt.tight_layout(); plt.show()

# %%
# Which roles get drafted at which pick slot? (flex picks / "counterpick" roles last)
ORDER = [("A", 1), ("B", 1), ("B", 2), ("A", 2), ("A", 3), ("B", 3), ("B", 4), ("A", 4), ("A", 5), ("B", 5)]
slot_role = np.zeros((10, 5))
for r in G.itertuples():
    sides = {"A": r.fp_side, "B": "red" if r.fp_side == "blue" else "blue"}
    for s, (t, k) in enumerate(ORDER):
        role = getattr(r, f"{sides[t]}_pick_roles")[k - 1]
        slot_role[s, ROLES.index(role)] += 1
slot_role /= slot_role.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(slot_role.T, cmap="magma", aspect="auto")
ax.set_xticks(range(10)); ax.set_xticklabels([f"{t}{k}" for t, k in ORDER])
ax.set_yticks(range(5)); ax.set_yticklabels(ROLES)
for i in range(10):
    for j in range(5):
        ax.text(i, j, f"{slot_role[i, j]:.0%}", ha="center", va="center", color="w" if slot_role[i, j] < .35 else "k", fontsize=8)
ax.set_title("Role filled at each draft slot (A = first-pick team)"); plt.tight_layout(); plt.show()

# %%
# Side / first pick advantage and Fearless pool shrinkage
G["fp_win"] = np.where(G.fp_side == "blue", G.blue_win, 1 - G.blue_win)
print(f"Blue side win rate: {G.blue_win.mean():.3f}   First-pick team win rate: {G.fp_win.mean():.3f}")
print(f"2026 games where red side had first pick: {(P26.fp_side == 'red').mean():.1%}")
gis = G.game_in_series.clip(upper=5).value_counts().sort_index()
print("Games by position in series (Fearless removes 10 more champions per previous game):")
print(pd.DataFrame({"games": gis, "champions locked by Fearless": (gis.index - 1) * 10}))

# %% [markdown]
# **EDA takeaways that shape the model**
# * **Popularity is very skewed** (long tail) → popularity baselines are strong; random is hopeless.
# * **The meta shifts patch to patch** → popularity must be *recent*, not all-time.
# * **Pros have narrow pools** (most of their games are on a handful of champions) → personalization via the drafting team's players should help.
# * **Roles are drafted in a predictable order** (e.g., supports/junglers early, top/mid often late as counterpicks) → the slot and the *still-open roles* constrain the pick.
# * **Fearless Draft** removes up to 40 champions in game 5 → the candidate set must be computed per game.

# %% [markdown]
# ## 3. Modeling
#
# ### 3.1 Formulation
# Each pick is a **query** $q$ = (game state, drafting team, slot). The candidates are the legal champions $\mathcal{C}_q$. A model assigns a score $s(q, c)$ and we rank $\mathcal{C}_q$ by score. This is the same structure as the course's implicit-feedback recommenders (one positive item per interaction, rank the rest), with a **sequential** element (earlier picks in the draft) and **personalization** (the drafting players).
#
# ### 3.2 Features (all computed *causally*)
# We stream through games in chronological order. Before each game we compute features from counts of **previous games only**, then update the counts with that game. Features for candidate $c$:
#
# | Feature | Intuition | Course concept |
# |---|---|---|
# | `glob_pop` | all-time pick count | popularity baseline |
# | `meta_pick`, `meta_presence` | exponentially-decayed (14-day half-life) pick / pick+ban counts | temporal dynamics |
# | `role_fit` | max over the team's **open roles** of recent $P(c \mid \text{role})$ | |
# | `player_pool`, `player_recent`, `player_share` | max over the team's open-role players of how often they've played $c$ (all-time, 60-day decay, share) | personalization / user history |
# | `team_pool` | how often this team has picked $c$ | |
# | `opp_pool` | how much the **enemy** open-role players like $c$ ("deny" picks) | |
# | `ally_syn`, `enemy_ctr` | avg lift of $c$ with already-picked allies / enemies | item-to-item co-occurrence (Markov-style) |
# | `slot_prior` | $\log P(c \mid \text{slot})$ — "blind-pickable" champions go early | sequential |
# | `bpr` | BPR latent-factor score, max over open-role players | latent factor model (BPR) |
#
# **Note on information leakage.** We use which roles each *earlier* pick went to (to know which roles are still open). In reality flex picks hide this until the game starts, so this is an optimistic simplification; the pick being predicted itself never leaks. **In §4.1 we quantify this** by re-running everything with role-agnostic features.
#
# ### 3.3 Models
# * **Baselines**: each a single-signal ranker (random, popularity, meta, role-aware meta, player pool, co-occurrence, BPR).
# * **Logistic-regression ranker**: a linear model over all features, trained to separate the true pick from sampled legal negatives (pointwise learning-to-rank).
# * **Gradient-boosted trees ranker** (`HistGradientBoostingClassifier`): same training data, captures non-linear interactions (e.g., "player pool matters a lot, but only if the role is open").
#
# ### 3.4 Temporal split
# | Period | Use |
# |---|---|
# | 2025 | history only: warm-up for counts; BPR training data |
# | 2026-01-01 → 2026-07-31 | ranker training (BPR feature is out-of-sample here) |
# | 2026-08-01 → 2026-09-14 | validation (model selection) |
# | 2026-09-15 → 2026-11-29 | **test** (incl. Worlds 2026) |

# %%
TRAIN_START, VAL_START, TEST_START = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-15")
champs = sorted(set(all_picks) | set(all_bans))
C = len(champs); cidx = {c: i for i, c in enumerate(champs)}
print(f"{C} champions in the candidate universe")
print("games per split:", {"history(2025)": int((G.date < TRAIN_START).sum()),
                           "train": int(((G.date >= TRAIN_START) & (G.date < VAL_START)).sum()),
                           "val": int(((G.date >= VAL_START) & (G.date < TEST_START)).sum()),
                           "test": int((G.date >= TEST_START).sum())})

# %% [markdown]
# ### 3.5 BPR latent-factor model (player × champion)
# Bayesian Personalized Ranking from class: each time player $u$ plays champion $i$, sample a champion $j$ and maximize $\ln\sigma(\hat{x}_{ui} - \hat{x}_{uj})$ with $\hat{x}_{ui} = \beta_i + \gamma_u\cdot\gamma_i$. Trained on 2025 only (so it is out-of-sample for 2026). Implemented in NumPy with mini-batch SGD.

# %%
hist = G[G.date < TRAIN_START]
pairs, pid_index = [], {}
for r in hist.itertuples():
    for side in ("blue", "red"):
        ros = getattr(r, f"{side}_roster")
        for c, role in zip(getattr(r, f"{side}_picks"), getattr(r, f"{side}_pick_roles")):
            p = ros[role]
            pid_index.setdefault(p, len(pid_index))
            pairs.append((pid_index[p], cidx[c]))
pairs = np.array(pairs)

def train_bpr(pairs, n_users, n_items, k=16, epochs=40, lr=0.05, reg=1e-3, batch=4096, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.normal(0, 0.1, (n_users, k)); V = rng.normal(0, 0.1, (n_items, k)); b = np.zeros(n_items)
    for ep in range(epochs):
        perm = rng.permutation(len(pairs))
        for s in range(0, len(perm), batch):
            u, i = pairs[perm[s:s + batch]].T
            j = rng.integers(0, n_items, len(u))
            x = (U[u] * (V[i] - V[j])).sum(1) + b[i] - b[j]
            g = 1 / (1 + np.exp(x))                       # d/dx ln sigmoid(x) = sigmoid(-x)
            gu = g[:, None] * (V[i] - V[j]) - reg * U[u]
            gi = g[:, None] * U[u] - reg * V[i]
            gj = -g[:, None] * U[u] - reg * V[j]
            np.add.at(U, u, lr * gu); np.add.at(V, i, lr * gi); np.add.at(V, j, lr * gj)
            np.add.at(b, i, lr * (g - reg * b[i])); np.add.at(b, j, lr * (-g - reg * b[j]))
    return U, V, b

U_bpr, V_bpr, b_bpr = train_bpr(pairs, len(pid_index), C)

# Sanity check: AUC of BPR on 2026 H1 picks by players seen in 2025 (true champ vs random champ)
chk = [(pid_index[getattr(r, f"{s}_roster")[role]], cidx[c])
       for r in G[(G.date >= TRAIN_START) & (G.date < VAL_START)].itertuples() for s in ("blue", "red")
       for c, role in zip(getattr(r, f"{s}_picks"), getattr(r, f"{s}_pick_roles"))
       if getattr(r, f"{s}_roster")[role] in pid_index]
chk = np.array(chk); neg = RNG.integers(0, C, len(chk))
sc = lambda u, i: (U_bpr[u] * V_bpr[i]).sum(1) + b_bpr[i]
print(f"BPR: {len(pid_index)} players, {len(pairs):,} interactions; "
      f"AUC on future (2026 H1) picks = {np.mean(sc(chk[:, 0], chk[:, 1]) > sc(chk[:, 0], neg)):.3f}")

# %% [markdown]
# ### 3.6 Causal feature pipeline
# One chronological pass over all games. For each pick event we build the full feature matrix over all champions, apply the legality mask, then (a) for **training** events keep the true pick plus 20 random legal negatives, (b) for **validation/test** events keep the full candidate matrix so we can rank every legal champion. After each game, all counters are updated.

# %%
FEATS = ["glob_pop", "meta_pick", "meta_presence", "role_fit", "player_pool", "player_recent", "player_share",
         "team_pool", "opp_pool", "ally_syn", "enemy_ctr", "slot_prior", "bpr"]
F = len(FEATS)
HL_META, HL_PLAYER = 14.0, 60.0        # half-lives in days
N_NEG = 20

class Decayed:
    """A count vector that decays exponentially with a half-life (in days)."""
    def __init__(self, n, hl): self.v = np.zeros(n); self.t = None; self.hl = hl
    def at(self, t):
        if self.t is None: return self.v
        return self.v * 0.5 ** ((t - self.t) / self.hl)
    def add(self, t, idx, w=1.0):
        self.v = self.at(t); self.t = t; np.add.at(self.v, idx, w)

glob = np.zeros(C)
meta_pick, meta_pres = Decayed(C, HL_META), Decayed(C, HL_META)
role_meta = {r: Decayed(C, HL_META) for r in ROLES}
p_all = defaultdict(lambda: np.zeros(C))
p_rec = defaultdict(lambda: Decayed(C, HL_PLAYER))
t_all = defaultdict(lambda: np.zeros(C))
ally_co, enemy_co = np.zeros((C, C)), np.zeros((C, C))
n_team_games, n_games = 0, 0
team_champ = np.zeros(C)
slot_cnt = np.zeros((10, C))

def bpr_scores(pid):
    if pid in pid_index:
        return V_bpr @ U_bpr[pid_index[pid]] + b_bpr
    return b_bpr

def lift(co, a_list, denom_games, base):
    """mean over already-picked champions a of log((co[a,c]+1)/(E[a,c]+1)), E = expected co-occurrence."""
    if not a_list or denom_games == 0:
        return np.zeros(C)
    out = np.zeros(C)
    for a in a_list:
        expct = base[a] * base / denom_games
        out += np.log((co[a] + 1) / (expct + 1))
    return out / len(a_list)

ALT_COLS = [3, 4, 5, 6, 8, 12]           # role_fit, player_pool, player_recent, player_share, opp_pool, bpr
train_X, train_y, train_Xalt = [], [], []
eval_events = []                         # dicts for val/test events
game_records = []                        # for the win-prediction side study
series_used = defaultdict(set)

for r in G.itertuples():
    tday = (r.date - G.date.min()).total_seconds() / 86400
    split = "hist" if r.date < TRAIN_START else "train" if r.date < VAL_START else "val" if r.date < TEST_START else "test"
    fp = r.fp_side; op = "red" if fp == "blue" else "blue"
    side_of = {"A": fp, "B": op}
    picks = {s: [cidx[c] for c in getattr(r, f"{s}_picks")] for s in ("blue", "red")}
    proles = {s: getattr(r, f"{s}_pick_roles") for s in ("blue", "red")}
    ros = {s: getattr(r, f"{s}_roster") for s in ("blue", "red")}
    tid = {s: getattr(r, f"{s}_team") for s in ("blue", "red")}
    bans = {s: [cidx[c] for c in getattr(r, f"{s}_bans") if isinstance(c, str) and c in cidx] for s in ("blue", "red")}
    bans1 = {s: [cidx[c] for c in getattr(r, f"{s}_bans")[:3] if isinstance(c, str) and c in cidx] for s in ("blue", "red")}

    # --- quantities shared by all 10 pick events of this game (computed from past games only)
    mp, mpr = meta_pick.at(tday), meta_pres.at(tday)
    rm = {ro: role_meta[ro].at(tday) for ro in ROLES}
    rm = {ro: v / max(v.sum(), 1e-9) for ro, v in rm.items()}
    pa = {p: p_all[p] for s in ros for p in ros[s].values()}
    prc = {p: p_rec[p].at(tday) for p in pa}
    bpr_s = {p: bpr_scores(p) for p in pa}
    slot_prior = np.log((slot_cnt + 1) / (slot_cnt.sum(1, keepdims=True) + C))

    # role-agnostic versions of the role-dependent features (robustness check, §4.1):
    # use all 5 players of each team instead of only the players whose role is still open
    rf_all = np.max([rm[ro] for ro in ROLES], axis=0)
    agn = {}
    for s_ in ("blue", "red"):
        ps = list(ros[s_].values())
        agn[s_] = (np.max([np.log1p(pa[p]) for p in ps], axis=0), np.max([np.log1p(prc[p]) for p in ps], axis=0),
                   np.max([pa[p] / max(pa[p].sum(), 1) for p in ps], axis=0), np.max([bpr_s[p] for p in ps], axis=0))
    Xalt = {s_: np.column_stack([rf_all, agn[s_][0], agn[s_][1], agn[s_][2], agn[o_][0], agn[s_][3]]).astype(np.float32)
            for s_, o_ in (("blue", "red"), ("red", "blue"))}

    # record pre-game draft features for the win-prediction study
    comfort = {s: sum(np.log1p(pa[ros[s][role]][c]) for c, role in zip(picks[s], proles[s])) for s in ("blue", "red")}
    game_records.append({"split": split, "blue": picks["blue"], "red": picks["red"],
                         "blue_team": tid["blue"], "red_team": tid["red"], "fp_blue": int(fp == "blue"),
                         "comfort_diff": comfort["blue"] - comfort["red"], "blue_win": r.blue_win, "date": r.date})

    done = {"blue": [], "red": []}           # (champ, role) picked so far in this game
    for slot, (t, k) in enumerate(ORDER):
        s = side_of[t]; o = "red" if s == "blue" else "blue"
        true_c = picks[s][k - 1]
        if split != "hist":
            unavailable = set(series_used[r.series]) | set(bans1["blue"]) | set(bans1["red"])
            if slot >= 6:
                unavailable |= set(bans["blue"]) | set(bans["red"])
            unavailable |= {c for c, _ in done["blue"]} | {c for c, _ in done["red"]}
            legal = np.ones(C, bool); legal[list(unavailable)] = False
            if legal[true_c]:
                open_roles = [ro for ro in ROLES if ro not in {x for _, x in done[s]}]
                open_p = [ros[s][ro] for ro in open_roles]
                opp_open = [ros[o][ro] for ro in ROLES if ro not in {x for _, x in done[o]}]
                X = np.empty((C, F))
                X[:, 0] = np.log1p(glob)
                X[:, 1] = np.log1p(mp)
                X[:, 2] = np.log1p(mpr)
                X[:, 3] = np.max([rm[ro] for ro in open_roles], axis=0)
                X[:, 4] = np.max([np.log1p(pa[p]) for p in open_p], axis=0)
                X[:, 5] = np.max([np.log1p(prc[p]) for p in open_p], axis=0)
                X[:, 6] = np.max([pa[p] / max(pa[p].sum(), 1) for p in open_p], axis=0)
                X[:, 7] = np.log1p(t_all[tid[s]])
                X[:, 8] = np.max([np.log1p(pa[p]) for p in opp_open], axis=0) if opp_open else 0
                X[:, 9] = lift(ally_co, [c for c, _ in done[s]], n_team_games, team_champ)
                X[:, 10] = lift(enemy_co, [c for c, _ in done[o]], n_games, team_champ)
                X[:, 11] = slot_prior[slot]
                X[:, 12] = np.max([bpr_s[p] for p in open_p], axis=0)
                if split == "train":
                    cand = np.flatnonzero(legal & (np.arange(C) != true_c))
                    neg = RNG.choice(cand, size=min(N_NEG, len(cand)), replace=False)
                    rows = np.concatenate([[true_c], neg])
                    train_X.append(X[rows]); train_y.append(np.r_[1, np.zeros(len(neg))])
                    xa = X[rows].copy(); xa[:, ALT_COLS] = Xalt[s][rows]; train_Xalt.append(xa)
                else:
                    seen_players = sum(pa[p].sum() > 0 for p in open_p) / len(open_p)
                    eval_events.append({"split": split, "X": X.astype(np.float32), "Xalt": Xalt[s], "legal": legal, "true": true_c,
                                        "slot": slot, "league": r.league, "game_in_series": r.game_in_series,
                                        "player_known": seen_players, "true_role": proles[s][k - 1]})
        done[s].append((true_c, proles[s][k - 1]))

    # --- update all counters with this game
    for s in ("blue", "red"):
        o = "red" if s == "blue" else "blue"
        for c, ro in zip(picks[s], proles[s]):
            p = ros[s][ro]
            p_all[p][c] += 1; p_rec[p].add(tday, [c]); role_meta[ro].add(tday, [c])
            t_all[tid[s]][c] += 1
        idx = np.array(picks[s])
        ally_co[np.ix_(idx, idx)] += 1 - np.eye(5)
        enemy_co[np.ix_(idx, np.array(picks[o]))] += 1
        team_champ[idx] += 1
    allp = picks["blue"] + picks["red"]
    glob[allp] += 1
    meta_pick.add(tday, allp)
    meta_pres.add(tday, allp + bans["blue"] + bans["red"])
    for slot, (t, k) in enumerate(ORDER):
        slot_cnt[slot, picks[side_of[t]][k - 1]] += 1
    n_team_games += 2; n_games += 1
    series_used[r.series] |= set(allp)

train_X = np.vstack(train_X); train_y = np.concatenate(train_y); train_Xalt = np.vstack(train_Xalt)
val_ev = [e for e in eval_events if e["split"] == "val"]
test_ev = [e for e in eval_events if e["split"] == "test"]
print(f"training rows: {len(train_X):,} ({int(train_y.sum()):,} pick events)  |  val events: {len(val_ev):,}  test events: {len(test_ev):,}")

# %% [markdown]
# ### 3.7 Training the learned rankers
# Pointwise learning-to-rank: binary classification of (query, candidate) rows into *picked* vs. *not picked*, then rank candidates by predicted probability. We tune the regularization strength of logistic regression and the tree depth/iterations of gradient boosting on the **validation** period (MRR).

# %%
def evaluate(score_fn, events, rng_seed=0):
    """Rank the true champion among legal candidates. Ties are broken randomly."""
    rng = np.random.default_rng(rng_seed)
    ranks = np.empty(len(events))
    for n, e in enumerate(events):
        s = score_fn(e).astype(float) + rng.random(C) * 1e-9
        s = np.where(e["legal"], s, -np.inf)
        ranks[n] = 1 + np.sum(s > s[e["true"]])
    return ranks

def metrics(ranks):
    return {"Hit@1": np.mean(ranks <= 1), "Hit@5": np.mean(ranks <= 5), "Hit@10": np.mean(ranks <= 10), "MRR": np.mean(1 / ranks)}

scaler = StandardScaler().fit(train_X)
Xs = scaler.transform(train_X)

best = None
for Creg in [0.001, 0.01, 0.1, 1.0]:
    lr = LogisticRegression(C=Creg, max_iter=2000).fit(Xs, train_y)
    m = metrics(evaluate(lambda e: scaler.transform(e["X"]) @ lr.coef_[0], val_ev))
    print(f"LogReg C={Creg:<6} val MRR={m['MRR']:.4f}  Hit@5={m['Hit@5']:.3f}")
    if best is None or m["MRR"] > best[0]:
        best = (m["MRR"], Creg, lr)
lr_model = best[2]; print("-> chosen C =", best[1])

best = None
for depth, iters in [(4, 200), (6, 300), (8, 400)]:
    gb = HistGradientBoostingClassifier(max_depth=depth, max_iter=iters, learning_rate=0.1, random_state=0).fit(train_X, train_y)
    m = metrics(evaluate(lambda e: gb.predict_proba(e["X"])[:, 1], val_ev))
    print(f"GBT depth={depth} iters={iters}  val MRR={m['MRR']:.4f}  Hit@5={m['Hit@5']:.3f}")
    if best is None or m["MRR"] > best[0]:
        best = (m["MRR"], (depth, iters), gb)
gb_model = best[2]; print("-> chosen (depth, iters) =", best[1])

# %% [markdown]
# **Model trade-offs**
# * *Popularity / meta baselines*: trivial and fast, no personalization; meta needs a decay window choice.
# * *Player pool*: strong, interpretable personalization; fails for new players (cold start) and ignores the draft context.
# * *Co-occurrence*: captures synergy/counters but is noisy for rare pairs and quadratic in #champions.
# * *BPR*: smooths sparse player histories (generalizes to similar champions) but is static, trained once, and blind to draft state.
# * *Logistic regression*: combines signals, cheap, interpretable weights — but linear (cannot learn "pool matters only for open roles at this slot").
# * *Gradient boosting*: learns interactions; less interpretable, more hyperparameters, slower to score 170 candidates per query.

# %% [markdown]
# ## 4. Evaluation
#
# **Protocol.** For every pick in the test period (15 Sep – 29 Nov 2026), each model ranks all legal champions (bans, earlier picks, and Fearless-locked champions removed). We report Hit@1/5/10 and MRR.
#
# **Why these metrics?** Each query has exactly one correct item, so precision/recall@k collapse to Hit@k. Accuracy (= Hit@1) alone is too harsh: in drafting, a top-5 shortlist is what a coach actually prepares for. MRR summarizes the whole ranking in one number. AUC would be dominated by the many easy negatives (off-meta champions nobody picks), so it overstates quality.

# %%
FI = {f: i for i, f in enumerate(FEATS)}
tiny = lambda e, f: 1e-3 * e["X"][:, FI[f]]      # small tie-breaker / back-off signal
models = {
    "Random (legal)":            lambda e: np.zeros(C),
    "Global popularity":         lambda e: e["X"][:, FI["glob_pop"]],
    "Recent meta (14d decay)":   lambda e: e["X"][:, FI["meta_pick"]],
    "Role-aware meta":           lambda e: e["X"][:, FI["role_fit"]] + tiny(e, "meta_pick"),
    "Player pool (+meta backoff)": lambda e: e["X"][:, FI["player_pool"]] + 0.05 * e["X"][:, FI["role_fit"]],
    "Co-occurrence (syn+ctr)":   lambda e: e["X"][:, FI["ally_syn"]] + e["X"][:, FI["enemy_ctr"]] + tiny(e, "meta_pick"),
    "BPR (player x champion)":   lambda e: e["X"][:, FI["bpr"]],
    "Logistic regression ranker": lambda e: scaler.transform(e["X"]) @ lr_model.coef_[0],
    "Gradient-boosted ranker":   lambda e: gb_model.predict_proba(e["X"])[:, 1],
}
test_ranks = {name: evaluate(fn, test_ev) for name, fn in models.items()}
results = pd.DataFrame({name: metrics(r) for name, r in test_ranks.items()}).T
results["avg #legal"] = np.mean([e["legal"].sum() for e in test_ev])
results.style.format("{:.3f}").background_gradient(subset=["Hit@1", "Hit@5", "Hit@10", "MRR"], cmap="Greens")

# %%
# Uncertainty: bootstrap 95% CI of MRR difference (GBT vs best baseline), resampling test events
best_base = results.drop(["Logistic regression ranker", "Gradient-boosted ranker"]).MRR.idxmax()
a, b = 1 / test_ranks["Gradient-boosted ranker"], 1 / test_ranks[best_base]
boot = [np.mean((a - b)[idx]) for idx in RNG.integers(0, len(a), (1000, len(a)))]
print(f"Best baseline: {best_base}. GBT - baseline MRR = {np.mean(a - b):.4f}, 95% CI [{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]")
print("(Note: picks within a game are correlated, so this CI is somewhat optimistic.)")

# %%
# Breakdowns: by pick slot, by player history, by league tier
ev_df = pd.DataFrame([{k: e[k] for k in ("slot", "league", "game_in_series", "player_known", "true_role")} for e in test_ev])
for name in ["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]:
    ev_df[name] = 1 / test_ranks[name]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
by_slot = ev_df.groupby("slot")[["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]].mean()
by_slot.index = [f"{t}{k}" for t, k in ORDER]
by_slot.plot(marker="o", ax=axes[0]); axes[0].set_ylabel("MRR"); axes[0].set_title("MRR by draft slot (A = first-pick team)")
axes[0].set_xticks(range(10)); axes[0].set_xticklabels(by_slot.index)
by_g = ev_df.groupby(ev_df.game_in_series.clip(upper=5))[["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]].mean()
by_g.plot(marker="o", ax=axes[1]); axes[1].set_xlabel("game number in series (Fearless)"); axes[1].set_ylabel("MRR")
axes[1].set_title("MRR by game in series")
plt.tight_layout(); plt.show()

MAJOR = {"LCK", "LPL", "LEC", "LCS", "LTA N", "LTA S", "CBLOL", "LCP", "MSI", "WLDs", "EWC"}
ev_df["tier"] = np.where(ev_df.league.isin(MAJOR), "major / international", "regional & academy")
ev_df["history"] = pd.cut(ev_df.player_known, [-0.01, 0.99, 1.0], labels=["some open-role players unseen", "all open-role players seen"])
display(pd.concat([ev_df.groupby("tier")[["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]].mean(),
                   ev_df.groupby("history", observed=True)[["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]].mean(),
                   ev_df.groupby("true_role")[["Recent meta (14d decay)", "Player pool (+meta backoff)", "Gradient-boosted ranker"]].mean()]).round(3)
        .rename_axis("MRR by subgroup"))

# %%
# What did the linear ranker learn? (standardized coefficients)
coef = pd.Series(lr_model.coef_[0], index=FEATS).sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
coef.plot.barh(ax=ax, color=np.where(coef > 0, "#55A868", "#C44E52"))
ax.set_title("Logistic-regression ranker: standardized coefficients"); plt.tight_layout(); plt.show()

# Ablation: drop one feature group at a time from the logistic regression ranker (validation MRR)
groups = {"meta/popularity": ["glob_pop", "meta_pick", "meta_presence"], "role fit": ["role_fit"],
          "player pool": ["player_pool", "player_recent", "player_share"], "team pool": ["team_pool"],
          "opponent pool": ["opp_pool"], "co-occurrence": ["ally_syn", "enemy_ctr"], "slot prior": ["slot_prior"], "BPR": ["bpr"]}
abl = {}
for gname, fs in groups.items():
    keep = [FI[f] for f in FEATS if f not in fs]
    sc_ = StandardScaler().fit(train_X[:, keep])
    m_ = LogisticRegression(C=lr_model.C, max_iter=2000).fit(sc_.transform(train_X[:, keep]), train_y)
    abl[gname] = metrics(evaluate(lambda e: sc_.transform(e["X"][:, keep]) @ m_.coef_[0], test_ev))["MRR"]
full = results.loc["Logistic regression ranker", "MRR"]
print(pd.Series({k: v - full for k, v in abl.items()}).sort_values().round(5).rename("test MRR change when removed").to_string())

# %%
# Example: what does the model recommend in a real Worlds 2026 draft?
inv = {i: c for c, i in cidx.items()}
wl = [i for i, e in enumerate(test_ev) if e["league"] == "WLDs" and e["slot"] in (0, 6, 9)]
for i in wl[-3:]:
    e = test_ev[i]
    s = np.where(e["legal"], gb_model.predict_proba(e["X"])[:, 1], -np.inf)
    top5 = [inv[j] for j in np.argsort(-s)[:5]]
    print(f"slot {ORDER[e['slot']][0]}{ORDER[e['slot']][1]} ({e['true_role']}): true = {inv[e['true']]:<12} model top-5 = {top5}")

# %% [markdown]
# ### 4.1 Robustness: how much do we gain from knowing which roles are still open?
# Our main features assume we know which role each *earlier* pick went to (so we know which roles, and therefore which players, are still "open"). In real pro drafts, **flex picks** (champions playable in several roles) hide this until the game loads, so this is optimistic.
#
# To measure how optimistic, we re-train and re-evaluate with **role-agnostic** versions of every role-dependent feature: `role_fit` becomes the max over *all* roles, and the player-pool, BPR and opponent-pool features take the max over *all five* players on the team, not only the open-role ones. Everything else (draft context, meta, Fearless legality) is unchanged.

# %%
def with_alt(e):
    Xa = e["X"].copy(); Xa[:, ALT_COLS] = e["Xalt"]; return Xa

sc_a = StandardScaler().fit(train_Xalt)
lr_a = LogisticRegression(C=lr_model.C, max_iter=2000).fit(sc_a.transform(train_Xalt), train_y)
gb_a = HistGradientBoostingClassifier(max_depth=gb_model.max_depth, max_iter=gb_model.max_iter,
                                      learning_rate=0.1, random_state=0).fit(train_Xalt, train_y)
agnostic = {
    "Player pool (+meta backoff)": lambda e: with_alt(e)[:, FI["player_pool"]] + 0.05 * with_alt(e)[:, FI["role_fit"]],
    "Logistic regression ranker":  lambda e: sc_a.transform(with_alt(e)) @ lr_a.coef_[0],
    "Gradient-boosted ranker":     lambda e: gb_a.predict_proba(with_alt(e))[:, 1],
}
agn_ranks = {n: evaluate(fn, test_ev) for n, fn in agnostic.items()}
rob = pd.concat({"roles known (main)": results.loc[list(agnostic), ["Hit@5", "MRR"]],
                 "roles unknown (flex-safe)": pd.DataFrame({n: metrics(r) for n, r in agn_ranks.items()}).T[["Hit@5", "MRR"]]}, axis=1)
rob.loc["Role-aware meta (needs roles)"] = list(results.loc["Role-aware meta", ["Hit@5", "MRR"]]) + [np.nan, np.nan]
rob.loc["Recent meta (needs no roles)"] = list(results.loc["Recent meta (14d decay)", ["Hit@5", "MRR"]]) * 2
display(rob.round(3))

by_slot_a = pd.DataFrame({"roles known": ev_df.groupby("slot")["Gradient-boosted ranker"].mean().values,
                          "roles unknown": pd.Series(1 / agn_ranks["Gradient-boosted ranker"]).groupby(ev_df.slot).mean().values},
                         index=[f"{t}{k}" for t, k in ORDER])
ax = by_slot_a.plot(marker="o", figsize=(7, 3.5)); ax.set_ylabel("MRR (GBT ranker)")
ax.set_title("Value of knowing open roles, by draft slot"); plt.tight_layout(); plt.show()
display(by_slot_a.T.round(3))

# %% [markdown]
# **Takeaway.**
# * Role knowledge matters most for the **last picks** (A5: 0.45 → 0.37 MRR, B5: 0.43 → 0.32): with one role left, knowing roles pins down exactly which player is picking and therefore their champion pool. Early picks barely change (A1: 0.46 → 0.44), since all roles are open anyway.
# * Overall, the GBT ranker drops from 0.403 to 0.359 MRR (Hit@5 0.60 → 0.54), but it is **still far above every baseline** (recent meta, which needs no role info: 0.180 MRR). The draft context (allies already picked, meta, slot) carries most of the signal.
# * Interesting reversal: without role info the **linear model (0.370) beats the trees (0.359)**. The trees apparently exploit sharp role-dependent interactions that disappear once roles are hidden, while the linear model degrades more gracefully.
# * The "roles unknown" numbers are an honest lower bound; a real analyst is somewhere in between, since most champions are *not* flex picks and their role is obvious.

# %% [markdown]
# ### 4.2 Side study: does the draft predict who wins?
# A natural follow-up question: if we can predict drafts, can drafts predict results? We predict `blue_win` for each game using information available after the draft:
# * **Blue-side baseline**: always predict blue.
# * **Elo**: team strength only (causal Elo, K=24, updated after each game).
# * **Draft only**: champion one-hot (+1 blue, −1 red), first-pick indicator, and "comfort" difference (how often each player has played their champion).
# * **Elo + draft**.
#
# Same temporal split: train on 2026-01 → 2026-09-14, test on the test period.

# %%
elo = defaultdict(lambda: 1500.0)
for g in game_records:
    eb, er = elo[g["blue_team"]], elo[g["red_team"]]
    g["elo_diff"] = eb - er
    pb = 1 / (1 + 10 ** (-(eb - er) / 400))
    elo[g["blue_team"]] += 24 * (g["blue_win"] - pb); elo[g["red_team"]] -= 24 * (g["blue_win"] - pb)
W = pd.DataFrame(game_records)
W = W[W.split != "hist"]

def win_features(df, use_elo, use_draft):
    cols = []
    if use_elo:
        cols.append(df[["elo_diff"]].values / 100)
    if use_draft:
        oh = np.zeros((len(df), C))
        for n, (b_, r_) in enumerate(zip(df.blue, df.red)):
            oh[n, b_] += 1; oh[n, r_] -= 1
        cols += [oh, df[["fp_blue", "comfort_diff"]].values]
    return np.hstack(cols)

wtr, wte = W[W.split.isin(["train", "val"])], W[W.split == "test"]
rows = {"Always blue": {"Accuracy": accuracy_score(wte.blue_win, np.ones(len(wte))), "AUC": 0.5,
                        "Log loss": log_loss(wte.blue_win, np.full(len(wte), wtr.blue_win.mean()))}}
for name, ue, ud in [("Elo only", True, False), ("Draft only", False, True), ("Elo + draft", True, True)]:
    m = LogisticRegression(C=0.1, max_iter=3000).fit(win_features(wtr, ue, ud), wtr.blue_win)
    pr = m.predict_proba(win_features(wte, ue, ud))[:, 1]
    rows[name] = {"Accuracy": accuracy_score(wte.blue_win, pr > 0.5), "AUC": roc_auc_score(wte.blue_win, pr), "Log loss": log_loss(wte.blue_win, pr)}
print(f"train games: {len(wtr):,}, test games: {len(wte):,}")
pd.DataFrame(rows).T.round(3)

# %% [markdown]
# **Takeaway:** team strength (Elo) is far more predictive of the winner than the draft itself. The draft adds at most a small amount on top of Elo — consistent with prior work finding drafts alone give only modest win-prediction accuracy. This is also a nice sanity check on our main task: teams pick champions their players are comfortable on and that fit the meta, and *those* choices are predictable — but the outcome depends mostly on who is playing.

# %% [markdown]
# ## 5. Related work
#
# * **DraftRec** (Lee, Hwang, Kim, Lee & Choo, *WWW 2022*, "DraftRec: Personalized Draft Recommendation for Winning in Multi-Player Online Battle Arena Games"). The closest work: a hierarchical model (a *player network* and a *match network*) over solo-queue LoL and Dota 2 drafts that models each player's champion history and the draft context, trained to jointly predict the next pick and the match outcome. Their key finding — that player-level personalization substantially improves pick prediction over popularity — matches ours (player-pool features are the most important signal in our ablation). We use pro data instead of solo-queue, simpler (course) models, and must handle Fearless Draft and first-selection rules.
# * **Dota 2 draft prediction.** Summerville, Cook & Steenhuisen (*AIIDE 2016*, "Draft-Analysis of the Ancients: Predicting Draft Picks in DotA 2 Using Machine Learning") predict the next hero picked in professional Dota 2 drafts with Bayes nets and LSTMs — the same task formulation as ours (next pick given the draft so far). Hanke & Chaimowicz (2017, "A Recommender System for Hero Line-Ups in MOBA Games", AIIDE) recommend heroes using association rules mined from match data, similar in spirit to our co-occurrence (synergy/counter) features.
# * **Draft as search.** Chen et al. (*RecSys 2018*, "The Art of Drafting: A Team-Oriented Hero Recommendation System for Multiplayer Online Battle Arena Games") use Monte-Carlo tree search with a win-rate predictor to recommend *optimal* picks, rather than predicting what *humans* will pick as we do.
# * **Win prediction from drafts.** Semenov et al. (*AIST 2016*, "Performance of Machine Learning Algorithms in Predicting Game Outcome from Drafts in Dota 2") compare naive Bayes, logistic regression, gradient-boosted trees and **factorization machines** (best) for predicting the winner from the draft alone — the same model families as our side study, and factorization machines would be a natural course-model extension to capture champion–champion interactions. Our side study finds the draft carries some signal (AUC ≈ 0.61) but much less than team strength (Elo, AUC ≈ 0.68).
# * **Course methods.** Our framing is standard implicit-feedback recommendation: popularity baselines, BPR (Rendle et al., *UAI 2009*), item-to-item co-occurrence / Markov-chain style sequential signals (cf. FPMC, Rendle et al., *WWW 2010*), and temporal dynamics (decayed popularity, cf. Koren, *KDD 2009*).
#
# **How our results compare.** Like DraftRec, we find personalization is a major signal — but in our setting the *draft context* (which roles are open, which allies are already locked in, e.g., bot–support duos) turns out to be at least as important: co-occurrence is the most valuable feature group in the ablation, and BPR adds nothing once raw player-pool counts are present. Results are not directly comparable to prior numbers: prior work uses solo-queue (DraftRec, millions of games) or Dota 2 (more heroes, different draft rules), while we have ~18k pro games with Fearless and first-selection rules that shrink and reshape the candidate set.
#
# ## Conclusion
# * Next-pick prediction in pro drafts is a personalized, sequential recommendation problem. The strongest signals are the draft context (allies already picked, open roles, pick slot), the drafting players' champion pools, and the recent meta; all-time popularity is weak because the meta moves fast.
# * A learned ranker combining popularity, meta, role, player/team pools, co-occurrence, and BPR clearly beats every single-signal baseline.
# * Knowing which roles are open is worth ~0.04 MRR (mostly in the last picks); even without it, the learned rankers keep ~90% of their performance.
# * Limitations: flex picks (partly addressed in §4.1), static BPR, no explicit modeling of the opponent's *ban* strategy. Future work: sequence models (SASRec / Transformer over the draft) and predicting bans as well.
