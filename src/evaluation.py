import pandas as pd
import numpy as np
import random
import pickle
from itertools import combinations

# ---------------------------------------------------------------------------
# TRAIN / VALIDATION / TEST SPLIT (active - needed every run)
# ---------------------------------------------------------------------------

elite = pd.read_csv('data/boulder_elite.csv')
elite = elite.dropna(subset=['rank'])
elite_sorted = elite.sort_values(['season', 'event_id'])

TRAIN_SEASONS = list(range(2007, 2018))
VAL_SEASONS = [2018, 2019]
TEST_SEASONS = [2021, 2022, 2023, 2024]
EXCLUDED_SEASONS = [2020]

train = elite_sorted[elite_sorted['season'].isin(TRAIN_SEASONS)]
val = elite_sorted[elite_sorted['season'].isin(VAL_SEASONS)]
test = elite_sorted[elite_sorted['season'].isin(TEST_SEASONS)]
excluded = elite_sorted[elite_sorted['season'].isin(EXCLUDED_SEASONS)]
train_val = pd.concat([train, val]).sort_values(['season', 'event_id'])

total = len(elite_sorted)
print(f"Train: {len(train):,} rows, Val: {len(val):,}, Test: {len(test):,}, Excluded: {len(excluded):,}")

all_athlete_ids = elite_sorted['athlete_id'].unique()
STARTING_RATING = 1500


def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def cross_entropy_loss(predicted_prob, actual_outcome, epsilon=1e-15):
    p = np.clip(predicted_prob, epsilon, 1 - epsilon)
    return -(actual_outcome * np.log(p) + (1 - actual_outcome) * np.log(1 - p))


def brier_score(predicted_prob, actual_outcome):
    return (predicted_prob - actual_outcome) ** 2


def dynamic_k(n_appearances, k_min, k_max, c):
    return k_min + (k_max - k_min) / (1 + n_appearances / c)


def update_ratings_dynamic(ratings, athlete_a, rank_a, athlete_b, rank_b,
                             appearances, k_min, k_max, c):
    if rank_a < rank_b:
        actual_a, actual_b = 1, 0
    elif rank_a > rank_b:
        actual_a, actual_b = 0, 1
    else:
        actual_a, actual_b = 0.5, 0.5
    rating_a, rating_b = ratings[athlete_a], ratings[athlete_b]
    expected_a = expected_score(rating_a, rating_b)
    expected_b = expected_score(rating_b, rating_a)
    k_a = dynamic_k(appearances[athlete_a], k_min, k_max, c)
    k_b = dynamic_k(appearances[athlete_b], k_min, k_max, c)
    ratings[athlete_a] = rating_a + k_a * (actual_a - expected_a)
    ratings[athlete_b] = rating_b + k_b * (actual_b - expected_b)
    return ratings


def dynamic_k_per_event(train_data, eval_data, k_min=4, k_max=15, c=0.6):
    all_ids = pd.concat([train_data, eval_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}
    appearances = {a: 0 for a in all_ids}

    for (event_id, category), group in train_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    per_event_results = {}
    for (event_id, category), group in eval_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))

        event_loss, event_count = 0.0, 0
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            p = expected_score(ratings[a], ratings[b])
            actual = 1 if ra < rb else 0
            event_loss += cross_entropy_loss(p, actual)
            event_count += 1
        per_event_results[(event_id, category)] = {'loss_sum': event_loss, 'count': event_count}

        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    return per_event_results


events_dyn = dynamic_k_per_event(train, val)
total_dyn = sum(v['loss_sum'] for v in events_dyn.values()) / sum(v['count'] for v in events_dyn.values())
print(f"\nDynamic K (validation) sanity check: {total_dyn:.4f} (expect ~0.4303-0.4305)")


# ---------------------------------------------------------------------------
# ALL MODELS - FULLY DONE AND DOCUMENTED.
# FINAL TEST RESULTS: Elo Dynamic K 0.4595 | Elo K=6 0.4671 |
# Plackett-Luce 0.5195 | Elo K=32 0.5481 | Glicko-2 0.5730 | IRT 0.5924 |
# GRM 1.8729 (own scale, null baseline 1.7539).
# See individual .docx logs for full derivation, tuning, and diagnostics.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MARGIN-OF-VICTORY EXTENSION - FULLY DONE AND DOCUMENTED
# (session_log_stacking.docx / master_results_index.docx)
#
# ~30 variants tried (alpha sweep, field-size restriction, component
# isolation, re-tuned k_min/k_max/c) - best variant (alpha=0.5-1.0,
# sqrt-normalized) gave validation loss 0.4301 vs Dynamic K's 0.4303.
# Paired bootstrap: mean improvement 0.00024, 95% CI [-0.00018, 0.00071],
# includes zero - NOT statistically significant.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# LOGISTIC STACKING (DYNAMIC K + PLACKETT-LUCE) - FULLY DONE AND DOCUMENTED
# (full_session_log.docx)
#
# 5-fold event-level CV, L2 regularised, out-of-fold predictions only.
# Stacked out-of-fold validation loss 0.4297 vs Dynamic K alone 0.4303.
# Paired bootstrap: mean improvement 0.00069, 95% CI [-0.00053, 0.00190],
# includes zero - NOT statistically significant.
#
# OVERALL CONCLUSION OF THE ~30-VARIANT SEARCH: nothing beats Dynamic K
# with statistical significance. Treated as the final headline model.
#
# PL_LEARNING_RATE confirmed as 10000 (matches pl_rigorous_log.docx;
# verified 2026-08-24 by reproducing the exact 0.5195 test-set loss).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BOOTSTRAP CI EXTENSION TO ALL MODELS - FULLY DONE AND DOCUMENTED
# (bootstrap_extension_log.docx)
#
# PL, binary IRT, Glicko-2, and GRM were reconstructed, verified against
# documented test-set losses, and given the same event-level bootstrap
# treatment as the Elo variants. Per-event dicts saved to disk
# (dynk_test_per_event.pkl, pl_test_per_event.pkl, irt_test_per_event.pkl,
# glicko_test_per_event.pkl, grm_test_per_event.pkl, grm_null_per_event.pkl)
# and consumed by run_pl_bootstrap.py / run_irt_bootstrap.py /
# run_glicko_bootstrap.py / run_grm_bootstrap.py.
#
# Results (all significant):
#   Dynamic K vs Fixed K=6:      wins by 0.0076, CI [0.0049, 0.0103]
#   Dynamic K vs Plackett-Luce:  wins by 0.0600, CI [0.0465, 0.0735]
#   Dynamic K vs Binary IRT:     wins by 0.1327, CI [0.1084, 0.1566]
#   Dynamic K vs Glicko-2:       wins by 0.1130, CI [0.1016, 0.1231]
#   GRM vs its own null baseline: LOSES by 0.1188, CI [-0.1791, -0.0567]
#
# GRM's final adopted setting: learning_rate=0.005, n_epochs=50 (not 320 -
# 320 was the earlier threshold-projection debugging phase).
#
# The model-reconstruction code (PL/IRT/Glicko-2/GRM full definitions) has
# been removed from this file now that the per-event .pkl files are saved
# and verified - re-run only if the .pkl files need regenerating. See
# bootstrap_extension_log.docx for the complete code if needed again.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SPLIT-BOUNDARY ROBUSTNESS CHECK, EXTENDED TO DYNAMIC K - active, current step
#
# statistical_rigor_log.docx already confirmed K=6 stays optimal WITHIN
# the fixed-K family across two alternate train/validation windows. This
# extends that same check to the actual headline claim: does Dynamic K
# (at its tuned k_min=4, k_max=15, c=0.6 - not re-tuned per split,
# deliberately, since we're testing whether the EXISTING choice
# generalises) still beat Fixed K=6 under those same shifted windows?
#
# Reuses the exact two alternate splits from the original K=6 check, so
# this result sits directly alongside that one rather than introducing a
# new, different split choice.
#
# Trick: update_ratings_dynamic with k_min=k_max=6 collapses to a plain
# constant K=6 update (c becomes irrelevant when k_min==k_max), so Fixed
# K=6 and Dynamic K are computed with the exact same function - rules out
# any implementation-difference explanation for the result.
# ---------------------------------------------------------------------------

def evaluate_config_on_split(train_data, val_data, k_min, k_max, c):
    all_ids = pd.concat([train_data, val_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}
    appearances = {a: 0 for a in all_ids}

    for (event_id, category), group in train_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    total_loss, n = 0.0, 0
    for (event_id, category), group in val_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            p = expected_score(ratings[a], ratings[b])
            actual = 1 if ra < rb else 0
            total_loss += cross_entropy_loss(p, actual)
            n += 1
        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    return total_loss / n


# --- the exact two alternate splits from the original K=6 robustness check ---
alt1_train = elite_sorted[elite_sorted['season'].isin(range(2007, 2017))]
alt1_val = elite_sorted[elite_sorted['season'].isin([2017, 2018])]

alt2_train = elite_sorted[elite_sorted['season'].isin(range(2007, 2019))]
alt2_val = elite_sorted[elite_sorted['season'].isin([2019])]

print("\n=== Dynamic K robustness: does it still beat Fixed K=6 under a shifted split? ===")

split_robustness_results = {}
for split_name, tr, va in [
    ("Original split (2007-17 / 2018-19)", train, val),
    ("Alt split 1 (2007-16 / 2017-18)", alt1_train, alt1_val),
    ("Alt split 2 (2007-18 / 2019)", alt2_train, alt2_val),
]:
    fixed_k6_loss = evaluate_config_on_split(tr, va, k_min=6, k_max=6, c=1.0)  # c irrelevant when k_min==k_max
    dynamic_k_loss = evaluate_config_on_split(tr, va, k_min=4, k_max=15, c=0.6)
    winner = "Dynamic K" if dynamic_k_loss < fixed_k6_loss else "Fixed K=6"
    split_robustness_results[split_name] = {'k6': fixed_k6_loss, 'dynk': dynamic_k_loss, 'winner': winner}
    print(f"\n{split_name}")
    print(f"  Fixed K=6:   {fixed_k6_loss:.4f}")
    print(f"  Dynamic K:   {dynamic_k_loss:.4f}")
    print(f"  Winner: {winner} (gap: {abs(dynamic_k_loss - fixed_k6_loss):.4f})")

# sanity check reminder: the "Original split" row above should closely
# match 0.4346 (K=6) and 0.4305 (Dynamic K) from the documented results.
# If it doesn't, something's off in this check before trusting the two
# alternate-split rows.

# ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT — STEP 1: build the outcome, inspect before
# modeling anything.
#
# Reuses qual_tops / qual_zones / qual_top_attempts / qual_zone_attempts -
# the same four columns your margin-of-victory code already used, so no
# new data engineering, just a new way of combining them into an ORDINAL
# CATEGORY (rather than a continuous margin score).
#
# Category (worst to best):
#   0 = no zone
#   1 = zone only, no top
#   2 = topped, 4+ attempts ("grindy")
#   3 = topped, 2-3 attempts
#   4 = topped, 1 attempt ("flash")
#
# IMPORTANT: this step does NOT train anything yet. It just builds the
# category and prints its distribution, so we can catch sparsity problems
# (the same issue that forced capping zones at 6+ last time) before
# writing any model code around it.
# ---------------------------------------------------------------------------

def build_attempts_category(df):
    d = df[['event_id', 'season', 'athlete_id', 'category',
            'qual_tops', 'qual_zones', 'qual_top_attempts', 'qual_zone_attempts']].copy()
    d = d.dropna(subset=['qual_tops', 'qual_zones', 'qual_top_attempts', 'qual_zone_attempts'])
    d['round_id'] = d['event_id'].astype(str) + '_' + d['category']

    def categorize(row):
        if row['qual_tops'] <= 0:
            return 1 if row['qual_zones'] > 0 else 0
        # topped - categorize by attempts-to-top
        if row['qual_top_attempts'] <= 1:
            return 4
        elif row['qual_top_attempts'] <= 3:
            return 3
        else:
            return 2

    d['attempts_cat'] = d.apply(categorize, axis=1)
    return d


attempts_train = build_attempts_category(train)
attempts_val = build_attempts_category(val)
attempts_test = build_attempts_category(test)

print(f"Attempts-category train: {len(attempts_train):,} rows (dropped {len(train) - len(attempts_train):,} for missing attempts data)")
print(f"Attempts-category val: {len(attempts_val):,} rows")
print(f"Attempts-category test: {len(attempts_test):,} rows")

print("\nCategory distribution (train set):")
print(attempts_train['attempts_cat'].value_counts().sort_index())
print(f"\nAs % of train:")
print((attempts_train['attempts_cat'].value_counts(normalize=True).sort_index() * 100).round(1))

# how many rounds (event/category pairs) actually have observations in
# EVERY category? A round missing a category entirely can still be fit
# (thresholds just won't separate that boundary well), but if MOST rounds
# are missing several categories, that's a sparsity warning sign similar
# to the zones-capping issue.
category_coverage = attempts_train.groupby('round_id')['attempts_cat'].nunique()
print(f"\nRounds with all 5 categories present: {(category_coverage == 5).sum()} of {len(category_coverage)}")
print(f"Rounds with 3 or fewer categories present: {(category_coverage <= 3).sum()} of {len(category_coverage)}")

# rough average observations per (round, category) threshold - same
# diagnostic that flagged the original 7-8 category sparsity problem
avg_obs_per_round_category = len(attempts_train) / (len(category_coverage) * 5)
print(f"\nRough average observations per (round, category): {avg_obs_per_round_category:.1f}")
print("(for comparison: the original zones-based GRM had ~9 obs per threshold before capping)")

# ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT - STEP 1b: the category-2 bucket ("topped in
# 4+ attempts") swallowed 54% of the dataset - not usable. Before picking
# new boundaries, look at the actual attempts distribution among toppers
# so the split is data-driven rather than another guess.
# ---------------------------------------------------------------------------

toppers = attempts_train[attempts_train['qual_tops'] > 0]
print(f"Toppers in train set: {len(toppers):,} of {len(attempts_train):,} ({len(toppers)/len(attempts_train):.1%})")

print("\nFull distribution of qual_top_attempts among toppers:")
print(toppers['qual_top_attempts'].value_counts().sort_index())

print("\nQuartile boundaries of qual_top_attempts among toppers:")
print(toppers['qual_top_attempts'].describe())

# how would a few candidate 3-way splits of the topped group balance out?
for cuts in [(1, 2), (1, 3), (2, 4), (1, 4)]:
    low, high = cuts
    n_flash = (toppers['qual_top_attempts'] <= low).sum()
    n_mid = ((toppers['qual_top_attempts'] > low) & (toppers['qual_top_attempts'] <= high)).sum()
    n_grind = (toppers['qual_top_attempts'] > high).sum()
    print(f"\nSplit at <= {low} / {low+1}-{high} / > {high}:")
    print(f"  Category A (<= {low} attempts):  {n_flash:,} ({n_flash/len(toppers):.1%} of toppers)")
    print(f"  Category B ({low+1}-{high} attempts): {n_mid:,} ({n_mid/len(toppers):.1%} of toppers)")
    print(f"  Category C (> {high} attempts):   {n_grind:,} ({n_grind/len(toppers):.1%} of toppers)")

    # ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT - STEP 2: rebuild with median-based boundaries
# (1 / 2-5 / 6+ among toppers, instead of the original 1 / 2-3 / 4+ that
# left one bucket holding 54% of the data).
# ---------------------------------------------------------------------------

def build_attempts_category_v2(df):
    d = df[['event_id', 'season', 'athlete_id', 'category',
            'qual_tops', 'qual_zones', 'qual_top_attempts', 'qual_zone_attempts']].copy()
    d = d.dropna(subset=['qual_tops', 'qual_zones', 'qual_top_attempts', 'qual_zone_attempts'])
    d['round_id'] = d['event_id'].astype(str) + '_' + d['category']

    def categorize(row):
        if row['qual_tops'] <= 0:
            return 1 if row['qual_zones'] > 0 else 0
        if row['qual_top_attempts'] <= 1:
            return 4  # flash
        elif row['qual_top_attempts'] <= 5:
            return 3  # steady
        else:
            return 2  # grind

    d['attempts_cat'] = d.apply(categorize, axis=1)
    return d


attempts_train = build_attempts_category_v2(train)
attempts_val = build_attempts_category_v2(val)
attempts_test = build_attempts_category_v2(test)

print("Revised category distribution (train set):")
print(attempts_train['attempts_cat'].value_counts().sort_index())
print(f"\nAs % of train:")
print((attempts_train['attempts_cat'].value_counts(normalize=True).sort_index() * 100).round(1))

category_coverage = attempts_train.groupby('round_id')['attempts_cat'].nunique()
print(f"\nRounds with all 5 categories present: {(category_coverage == 5).sum()} of {len(category_coverage)}")
print(f"Rounds with 3 or fewer categories present: {(category_coverage <= 3).sum()} of {len(category_coverage)}")

avg_obs_per_round_category = len(attempts_train) / (len(category_coverage) * 5)
print(f"\nRough average observations per (round, category): {avg_obs_per_round_category:.1f}")

# ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT - STEP 3: train and evaluate on VALIDATION only
# (test stays untouched, same discipline as every other model). Reuses the
# exact verified GRM machinery from bootstrap_extension_log.docx (same
# cumulative-prob/gradient/threshold-projection logic), generalized to a
# variable category count instead of hardcoded zones, and pointed at the
# new attempts_cat outcome instead of zones.
#
# Deliberately NOT re-tuning learning_rate/n_epochs - reusing GRM's own
# confirmed setting (0.005, 50) as-is. This is the scoped-pilot trade-off
# we agreed on: testing whether attempts-richness helps at all, not a
# full from-scratch tuning search. If this shows real promise, a proper
# tuning pass would be the next step - but that's future work, not this
# pilot.
# ---------------------------------------------------------------------------

MAX_ATTEMPTS_CAT = 4


def ag_cumulative_prob(ability, thresholds, k):
    if k <= 0:
        return 1.0
    if k > MAX_ATTEMPTS_CAT:
        return 0.0
    z = ability - thresholds[k]
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))


def ag_category_prob(ability, thresholds, k):
    return ag_cumulative_prob(ability, thresholds, k) - ag_cumulative_prob(ability, thresholds, k + 1)


def ag_gradient(ability, thresholds, k):
    P_k = ag_cumulative_prob(ability, thresholds, k)
    P_k1 = ag_cumulative_prob(ability, thresholds, k + 1)
    denom = P_k - P_k1
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0 else -1e-12

    d_ability = (P_k * (1 - P_k) - P_k1 * (1 - P_k1)) / denom
    d_threshold_k = -P_k * (1 - P_k) / denom if 1 <= k <= MAX_ATTEMPTS_CAT else None
    d_threshold_k1 = P_k1 * (1 - P_k1) / denom if 1 <= (k + 1) <= MAX_ATTEMPTS_CAT else None
    return d_ability, d_threshold_k, d_threshold_k1


def ag_init_thresholds(round_ids):
    return {r: {k: v for k, v in zip(range(1, MAX_ATTEMPTS_CAT + 1), np.linspace(-2, 2, MAX_ATTEMPTS_CAT))}
            for r in round_ids}


def ag_update(ability, thresholds_dict, athlete_id, round_id, k, learning_rate):
    thresholds = thresholds_dict[round_id]
    d_ability, d_k, d_k1 = ag_gradient(ability[athlete_id], thresholds, k)
    ability[athlete_id] += learning_rate * d_ability
    if d_k is not None:
        thresholds[k] += learning_rate * d_k
    if d_k1 is not None:
        thresholds[k + 1] += learning_rate * d_k1


def ag_project_thresholds(thresholds, min_gap=0.01):
    values = [thresholds[k] for k in range(1, MAX_ATTEMPTS_CAT + 1)]
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            values[i] = values[i - 1] + min_gap
    return {k: v for k, v in zip(range(1, MAX_ATTEMPTS_CAT + 1), values)}


def ag_train(train_data, athlete_ids, learning_rate, n_epochs):
    ability = {a: 0.0 for a in athlete_ids}
    thresholds_dict = ag_init_thresholds(train_data['round_id'].unique())
    observations = list(zip(train_data['athlete_id'], train_data['round_id'], train_data['attempts_cat']))

    rng = random.Random(42)
    for epoch in range(n_epochs):
        rng.shuffle(observations)
        for athlete_id, round_id, k in observations:
            ag_update(ability, thresholds_dict, athlete_id, round_id, k, learning_rate)
        for round_id in thresholds_dict:
            thresholds_dict[round_id] = ag_project_thresholds(thresholds_dict[round_id])

    return ability, thresholds_dict


def ag_evaluate_cross_entropy(ability, thresholds_dict, eval_data):
    default_thresholds = {k: v for k, v in zip(range(1, MAX_ATTEMPTS_CAT + 1), np.linspace(-2, 2, MAX_ATTEMPTS_CAT))}
    total_loss = 0.0
    n = 0
    for _, row in eval_data.iterrows():
        a = ability.get(row['athlete_id'], 0.0)
        th = thresholds_dict.get(row['round_id'], default_thresholds)
        p = ag_category_prob(a, th, row['attempts_cat'])
        total_loss += -np.log(max(p, 1e-15))
        n += 1
    return total_loss / n


def ag_null_loss(eval_data, category_freqs):
    total_loss = 0.0
    n = 0
    for _, row in eval_data.iterrows():
        p = category_freqs.get(row['attempts_cat'], 1e-15)
        total_loss += -np.log(max(p, 1e-15))
        n += 1
    return total_loss / n


# --- train on TRAIN only, evaluate on VAL only - test stays untouched ---
ag_athlete_ids = pd.concat([attempts_train, attempts_val])['athlete_id'].unique()

print("\n=== GRM attempts-based pilot: training on train, evaluating on validation ===")
ag_ability, ag_thresholds = ag_train(attempts_train, ag_athlete_ids, learning_rate=0.005, n_epochs=50)

ag_val_loss = ag_evaluate_cross_entropy(ag_ability, ag_thresholds, attempts_val)
ag_category_freqs = attempts_train['attempts_cat'].value_counts(normalize=True)
ag_val_null = ag_null_loss(attempts_val, ag_category_freqs)

print(f"\nGRM attempts-pilot validation loss: {ag_val_loss:.4f}")
print(f"Null baseline validation loss: {ag_val_null:.4f}")
print(f"Gap: {ag_val_loss - ag_val_null:+.4f} ({'BEATS null' if ag_val_loss < ag_val_null else 'worse than null'})")

print(f"\n=== Comparison to the original zones-only GRM ===")
print(f"Original GRM (zones-only, 7 categories) test loss: 1.8729 vs null 1.7539 (gap +0.1190, worse)")
print(f"Attempts pilot (5 categories) validation loss: {ag_val_loss:.4f} vs null {ag_val_null:.4f} (gap {ag_val_loss - ag_val_null:+.4f})")
print("\n(Note: these two gaps are on different data splits (val vs test) and different category")
print(" counts, so they're not a precise apples-to-apples comparison - just a directional check")
print(" on whether the richer outcome moved things in a meaningfully different direction.)")

# DO NOT evaluate on the test set yet. Share this validation result first -
# if it's a clear beat-or-lose-to-null result, we'll decide together
# whether a final test-set confirmation is worth doing.

# ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT - STEP 4: is that +0.0061 gap real, or could it
# be noise? Same event-level bootstrap approach as everywhere else in the
# dissertation, run on VALIDATION (test still untouched) before deciding
# whether a final test confirmation is worth spending.
# ---------------------------------------------------------------------------

def ag_model_per_event(ability, thresholds_dict, eval_data):
    default_thresholds = {k: v for k, v in zip(range(1, MAX_ATTEMPTS_CAT + 1), np.linspace(-2, 2, MAX_ATTEMPTS_CAT))}
    per_event_results = {}
    for (event_id, category), group in eval_data.groupby(['event_id', 'category']):
        event_key = (event_id, category)
        loss_sum, count = 0.0, 0
        for _, row in group.iterrows():
            a = ability.get(row['athlete_id'], 0.0)
            th = thresholds_dict.get(row['round_id'], default_thresholds)
            p = ag_category_prob(a, th, row['attempts_cat'])
            loss_sum += -np.log(max(p, 1e-15))
            count += 1
        per_event_results[event_key] = {'loss_sum': loss_sum, 'count': count}
    return per_event_results


def ag_null_per_event(eval_data, category_freqs):
    per_event_results = {}
    for (event_id, category), group in eval_data.groupby(['event_id', 'category']):
        event_key = (event_id, category)
        loss_sum, count = 0.0, 0
        for _, row in group.iterrows():
            p = category_freqs.get(row['attempts_cat'], 1e-15)
            loss_sum += -np.log(max(p, 1e-15))
            count += 1
        per_event_results[event_key] = {'loss_sum': loss_sum, 'count': count}
    return per_event_results


ag_val_per_event = ag_model_per_event(ag_ability, ag_thresholds, attempts_val)
ag_val_null_per_event = ag_null_per_event(attempts_val, ag_category_freqs)

from bootstrap_utils import event_level_bootstrap_ci, paired_bootstrap_comparison

print("\n=== GRM attempts-pilot: is the small gap to null statistically real? ===")
event_level_bootstrap_ci(ag_val_null_per_event, label="Null baseline (val)")
event_level_bootstrap_ci(ag_val_per_event, label="Attempts pilot (val)")

print()
paired_bootstrap_comparison(ag_val_null_per_event, ag_val_per_event,
                             label_a="Null baseline", label_b="Attempts pilot")

# Interpretation guide:
# - If the paired CI EXCLUDES zero (null genuinely wins): same qualitative
#   conclusion as the original GRM, just with a much smaller effect size -
#   still a negative result, but a more nuanced one worth writing up as
#   "richer categories narrow the gap without closing it."
# - If the paired CI INCLUDES zero: the pilot and the null are
#   statistically indistinguishable on validation - genuinely interesting,
#   and would justify a final test-set confirmation to see if that holds.

# ---------------------------------------------------------------------------
# GRM ATTEMPTS-BASED PILOT - STEP 5 (FINAL): the validation result showed
# the pilot and null baseline are statistically indistinguishable - a
# meaningfully different picture from the original zones-only GRM, which
# lost SIGNIFICANTLY. That result earns the one-time test confirmation,
# same convention as every other model in this dissertation: refit on
# train+val combined, touch test exactly once.
# ---------------------------------------------------------------------------

attempts_train_val = build_attempts_category_v2(train_val)
ag_test_athlete_ids = pd.concat([attempts_train_val, attempts_test])['athlete_id'].unique()

print("\n=== GRM attempts-pilot: FINAL test-set confirmation (touched once) ===")
ag_ability_final, ag_thresholds_final = ag_train(
    attempts_train_val, ag_test_athlete_ids, learning_rate=0.005, n_epochs=50
)

ag_test_loss = ag_evaluate_cross_entropy(ag_ability_final, ag_thresholds_final, attempts_test)
ag_test_category_freqs = attempts_train_val['attempts_cat'].value_counts(normalize=True)
ag_test_null = ag_null_loss(attempts_test, ag_test_category_freqs)

print(f"\nGRM attempts-pilot TEST loss: {ag_test_loss:.4f}")
print(f"Null baseline TEST loss: {ag_test_null:.4f}")
print(f"Gap: {ag_test_loss - ag_test_null:+.4f} ({'BEATS null' if ag_test_loss < ag_test_null else 'worse than null'})")

# same bootstrap treatment as every other model - individual CIs, then
# the paired comparison that actually settles the question
ag_test_per_event = ag_model_per_event(ag_ability_final, ag_thresholds_final, attempts_test)
ag_test_null_per_event = ag_null_per_event(attempts_test, ag_test_category_freqs)

print("\n--- Individual CIs (test set) ---")
event_level_bootstrap_ci(ag_test_null_per_event, label="Null baseline (test)")
event_level_bootstrap_ci(ag_test_per_event, label="Attempts pilot (test)")

print()
paired_bootstrap_comparison(ag_test_null_per_event, ag_test_per_event,
                             label_a="Null baseline", label_b="Attempts pilot")

print("\n=== FINAL COMPARISON: original GRM vs attempts-based pilot (both test set) ===")
print(f"Original GRM (zones-only, 7 cat): 1.8729 vs null 1.7539 (gap +0.1190) - SIGNIFICANT loss")
print(f"Attempts pilot (5 cat):           {ag_test_loss:.4f} vs null {ag_test_null:.4f} (gap {ag_test_loss - ag_test_null:+.4f})")

with open('ag_test_per_event.pkl', 'wb') as f:
    pickle.dump(ag_test_per_event, f)
with open('ag_test_null_per_event.pkl', 'wb') as f:
    pickle.dump(ag_test_null_per_event, f)
print("\nSaved ag_test_per_event.pkl and ag_test_null_per_event.pkl to disk.")

# ---------------------------------------------------------------------------
# TEST-SET CALIBRATION + ECE, ALL FIVE BINARY-OUTCOME MODELS
#
# Every calibration table and ECE number in the dissertation so far is
# VALIDATION-set only (flagged as "NOT YET DONE" in three separate logs -
# dynamic_k_log.docx, final_test_results_log.docx, evaluation_overhaul_log.docx
# - and never actually closed out). The headline loss comparison (Table
# 6.1) is on TEST, so this closes the same kind of asymmetry the bootstrap
# CI extension closed for statistical significance.
#
# Self-contained: reintroduces the PL/IRT/Glicko-2 model code (dropped from
# the cleaned evaluation.py for speed, since only per-event loss sums were
# needed for the bootstrap work). Calibration needs the actual per-
# prediction probabilities, not pre-summed loss, hence retraining here.
#
# GRM is NOT included - its calibration is structurally different (pooled
# across ordinal thresholds, not a single favourite-vs-underdog prediction
# per pair) and already has its own separate treatment. Flagged as a
# possible further extension, not attempted here.
#
# calibration_table / expected_calibration_error are copied verbatim from
# your own validation-set code (calibration_comparison_log.docx /
# irt_rigorous_log.docx) - same methodology, just pointed at test.
# ---------------------------------------------------------------------------

def calibration_table(predictions, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_data = []
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            in_bin = [(p, a) for p, a in predictions if low <= p <= high]
        else:
            in_bin = [(p, a) for p, a in predictions if low <= p < high]
        if len(in_bin) == 0:
            continue
        bin_data.append({
            'bin': f"{low:.0%}-{high:.0%}",
            'avg_predicted': np.mean([p for p, a in in_bin]),
            'actual_win_rate': np.mean([a for p, a in in_bin]),
            'count': len(in_bin),
        })
    return bin_data


def expected_calibration_error(predictions, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    total_predictions = len(predictions)
    ece = 0.0
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            in_bin = [(p, a) for p, a in predictions if low <= p <= high]
        else:
            in_bin = [(p, a) for p, a in predictions if low <= p < high]
        if len(in_bin) == 0:
            continue
        avg_predicted = np.mean([p for p, a in in_bin])
        actual_rate = np.mean([a for p, a in in_bin])
        weight = len(in_bin) / total_predictions
        ece += weight * abs(avg_predicted - actual_rate)
    return ece


def print_calibration(predictions, label, ece_only=False):
    table = calibration_table(predictions)
    ece = expected_calibration_error(predictions)
    if not ece_only:
        print(f"\n--- {label} calibration (test set) ---")
        print(f"{'Bin':>10} | {'Avg predicted':>14} | {'Actual rate':>12} | {'Count':>8}")
        print("-" * 54)
        for row in table:
            print(f"{row['bin']:>10} | {row['avg_predicted']:>13.1%} | {row['actual_win_rate']:>11.1%} | {row['count']:>8,}")
    print(f"{label} ECE (test): {ece:.4f}")
    return ece


# ---------------------------------------------------------------------------
# 1. ELO - DYNAMIC K and FIXED K=6 (favourite-framed, same fix as the
# original validation calibration: predictions defined around whichever
# athlete the model currently rates higher, not raw pair order)
# ---------------------------------------------------------------------------

def collect_elo_test_predictions(train_val_data, test_data, k_min, k_max, c):
    all_ids = pd.concat([train_val_data, test_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}
    appearances = {a: 0 for a in all_ids}

    for (event_id, category), group in train_val_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    predictions = []
    for (event_id, category), group in test_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            if ratings[a] >= ratings[b]:
                favorite, underdog, fav_rank, dog_rank = a, b, ra, rb
            else:
                favorite, underdog, fav_rank, dog_rank = b, a, rb, ra
            p = expected_score(ratings[favorite], ratings[underdog])
            won = 1 if fav_rank < dog_rank else 0
            predictions.append((p, won))
        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    return predictions


dynk_test_preds = collect_elo_test_predictions(train_val, test, k_min=4, k_max=15, c=0.6)
k6_test_preds = collect_elo_test_predictions(train_val, test, k_min=6, k_max=6, c=1.0)

ece_dynk = print_calibration(dynk_test_preds, "Elo Dynamic K")
ece_k6 = print_calibration(k6_test_preds, "Elo Fixed K=6")


# ---------------------------------------------------------------------------
# 2. PLACKETT-LUCE (reintroduced - dropped from the cleaned file)
# ---------------------------------------------------------------------------

PL_SCALE = np.log(10) / 400
PL_LEARNING_RATE = 10000


def pl_strengths(ratings, athlete_order):
    thetas = np.array([ratings[a] for a in athlete_order]) * PL_SCALE
    thetas = thetas - thetas.max()
    return np.exp(thetas)


def pl_gradient_update(ratings, athlete_order, learning_rate):
    n = len(athlete_order)
    if n < 2:
        return ratings
    w = pl_strengths(ratings, athlete_order)
    suffix_sum = np.cumsum(w[::-1])[::-1]
    inv_suffix = 1.0 / suffix_sum
    cumulative_inv_suffix = np.cumsum(inv_suffix)
    grad_rating = (1 - w * cumulative_inv_suffix) * PL_SCALE
    for i, athlete_id in enumerate(athlete_order):
        ratings[athlete_id] += learning_rate * grad_rating[i]
    return ratings


def pl_pairwise_prob(ratings, athlete_a, athlete_b):
    w = pl_strengths(ratings, [athlete_a, athlete_b])
    return w[0] / (w[0] + w[1])


def collect_pl_test_predictions(train_val_data, test_data, learning_rate=PL_LEARNING_RATE):
    all_ids = pd.concat([train_val_data, test_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}

    for (event_id, category), group in train_val_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        ratings = pl_gradient_update(ratings, list(gs['athlete_id']), learning_rate)

    predictions = []
    for (event_id, category), group in test_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            if ratings[a] >= ratings[b]:
                favorite, underdog, fav_rank, dog_rank = a, b, ra, rb
            else:
                favorite, underdog, fav_rank, dog_rank = b, a, rb, ra
            p = pl_pairwise_prob(ratings, favorite, underdog)
            won = 1 if fav_rank < dog_rank else 0
            predictions.append((p, won))
        ratings = pl_gradient_update(ratings, list(gs['athlete_id']), learning_rate)

    return predictions


pl_test_preds = collect_pl_test_predictions(train_val, test)
ece_pl = print_calibration(pl_test_preds, "Plackett-Luce")


# ---------------------------------------------------------------------------
# 3. BINARY IRT (reintroduced - direct topped/not-topped, no favourite
# framing needed, same as the original validation calibration)
# ---------------------------------------------------------------------------

def build_irt_data(df):
    d = df[['event_id', 'season', 'athlete_id', 'category', 'qual_tops']].copy()
    d = d.dropna(subset=['qual_tops'])
    d['topped'] = (d['qual_tops'] > 0).astype(int)
    d['round_id'] = d['event_id'].astype(str) + '_' + d['category']
    return d


def irt_update(ability, difficulty, athlete_id, round_id, actual_topped, learning_rate):
    predicted_prob = 1 / (1 + np.exp(-(ability[athlete_id] - difficulty[round_id])))
    error = actual_topped - predicted_prob
    ability[athlete_id] += learning_rate * error
    difficulty[round_id] -= learning_rate * error


def train_irt(train_data, athlete_ids, learning_rate, n_epochs):
    ability = {a: 0.0 for a in athlete_ids}
    difficulty = {r: 0.0 for r in train_data['round_id'].unique()}
    observations = list(zip(train_data['athlete_id'], train_data['round_id'], train_data['topped']))
    rng = random.Random(42)
    for epoch in range(n_epochs):
        rng.shuffle(observations)
        for athlete_id, round_id, topped in observations:
            irt_update(ability, difficulty, athlete_id, round_id, topped, learning_rate)
    return ability, difficulty


irt_test_df = build_irt_data(test)
irt_train_val_df = build_irt_data(train_val)
irt_all_ids = pd.concat([build_irt_data(train), build_irt_data(val), irt_test_df])['athlete_id'].unique()

ability_irt, difficulty_irt = train_irt(irt_train_val_df, irt_all_ids, learning_rate=0.005, n_epochs=320)

irt_test_preds = []
for _, row in irt_test_df.iterrows():
    a = ability_irt.get(row['athlete_id'], 0.0)
    d = difficulty_irt.get(row['round_id'], 0.0)
    p = 1 / (1 + np.exp(-(a - d)))
    irt_test_preds.append((p, row['topped']))

ece_irt = print_calibration(irt_test_preds, "Binary IRT")


# ---------------------------------------------------------------------------
# 4. GLICKO-2 (reintroduced - favourite-framed, same sqrt-normalized
# version confirmed at test loss 0.5730)
# ---------------------------------------------------------------------------

GLICKO_SCALE = 173.7178
GLICKO_DEFAULT_RD = 350
GLICKO_DEFAULT_SIGMA = 0.06


def glicko_to_internal(rating, rd):
    return (rating - 1500) / GLICKO_SCALE, rd / GLICKO_SCALE


def g_glicko(phi):
    return 1 / np.sqrt(1 + 3 * phi**2 / np.pi**2)


def glicko_E(mu, mu_j, phi_j):
    return 1 / (1 + np.exp(-g_glicko(phi_j) * (mu - mu_j)))


def glicko_variance(mu, opponents_internal):
    v_inv = sum(g_glicko(phi_j)**2 * glicko_E(mu, mu_j, phi_j) * (1 - glicko_E(mu, mu_j, phi_j))
                for mu_j, phi_j in opponents_internal)
    return 1 / v_inv


def glicko_delta_sqrt_normalized(mu, opponents_internal, results, v):
    n = len(opponents_internal)
    total = sum(g_glicko(phi_j) * (s_j - glicko_E(mu, mu_j, phi_j))
                for (mu_j, phi_j), s_j in zip(opponents_internal, results))
    return v * (total / np.sqrt(n))


def glicko_volatility_update(phi, v, delta, sigma, tau=0.5, epsilon=1e-6):
    a = np.log(sigma**2)

    def f(x):
        ex = np.exp(x)
        num1 = ex * (delta**2 - phi**2 - v - ex)
        den1 = 2 * (phi**2 + v + ex)**2
        return (num1 / den1) - (x - a) / tau**2

    A = a
    if delta**2 > phi**2 + v:
        B = np.log(delta**2 - phi**2 - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau
    fA, fB = f(A), f(B)
    iterations = 0
    while abs(B - A) > epsilon:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB < 0:
            A, fA = B, fB
        else:
            fA = fA / 2
        B, fB = C, fC
        iterations += 1
        if iterations > 100:
            break
    return np.exp(A / 2), iterations


def glicko_update_period_sqrt_normalized(mu, phi, sigma, opponents_internal, results, tau=0.5):
    if len(opponents_internal) == 0:
        return mu, np.sqrt(phi**2 + sigma**2), sigma
    n = len(opponents_internal)
    v = glicko_variance(mu, opponents_internal)
    delta = glicko_delta_sqrt_normalized(mu, opponents_internal, results, v)
    new_sigma, _ = glicko_volatility_update(phi, v, delta, sigma, tau)
    phi_star = np.sqrt(phi**2 + new_sigma**2)
    new_phi = 1 / np.sqrt(1 / phi_star**2 + 1 / v)
    new_mu = mu + new_phi**2 * (sum(
        g_glicko(phi_j) * (s_j - glicko_E(mu, mu_j, phi_j))
        for (mu_j, phi_j), s_j in zip(opponents_internal, results)
    ) / np.sqrt(n))
    return new_mu, new_phi, new_sigma


def build_full_pairwise_games(athlete_ranks):
    athlete_games = {a: {'opponents': [], 'results': []} for a, _ in athlete_ranks}
    for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
        if ra == rb:
            continue
        s_a = 1 if ra < rb else 0
        athlete_games[a]['opponents'].append(b)
        athlete_games[a]['results'].append(s_a)
        athlete_games[b]['opponents'].append(a)
        athlete_games[b]['results'].append(1 - s_a)
    return athlete_games


def build_glicko_periods(df):
    return list(df.sort_values(['season', 'event_id']).groupby(['event_id', 'category'], sort=False))


def collect_glicko_test_predictions(train_data, eval_data, tau=0.1):
    athlete_state = {}

    def get_state(athlete_id):
        if athlete_id not in athlete_state:
            mu, phi = glicko_to_internal(1500, GLICKO_DEFAULT_RD)
            athlete_state[athlete_id] = {'mu': mu, 'phi': phi, 'sigma': GLICKO_DEFAULT_SIGMA, 'last_period': None}
        return athlete_state[athlete_id]

    def apply_period(athlete_ranks, period_idx):
        for athlete_id, _ in athlete_ranks:
            state = get_state(athlete_id)
            if state['last_period'] is not None:
                for _ in range(period_idx - state['last_period'] - 1):
                    state['phi'] = np.sqrt(state['phi']**2 + state['sigma']**2)
        athlete_games = build_full_pairwise_games(athlete_ranks)
        new_states = {}
        for athlete_id, _ in athlete_ranks:
            state = get_state(athlete_id)
            opp_internal = [(get_state(o)['mu'], get_state(o)['phi']) for o in athlete_games[athlete_id]['opponents']]
            results = athlete_games[athlete_id]['results']
            new_states[athlete_id] = glicko_update_period_sqrt_normalized(
                state['mu'], state['phi'], state['sigma'], opp_internal, results, tau)
        for athlete_id, (nm, nph, ns) in new_states.items():
            athlete_state[athlete_id] = {'mu': nm, 'phi': nph, 'sigma': ns, 'last_period': period_idx}

    train_periods = build_glicko_periods(train_data)
    for period_idx, ((event_id, category), group) in enumerate(train_periods):
        gs = group.sort_values('rank')
        apply_period(list(zip(gs['athlete_id'], gs['rank'])), period_idx)

    predictions = []
    eval_periods = build_glicko_periods(eval_data)
    for period_idx, ((event_id, category), group) in enumerate(eval_periods):
        continuing_idx = len(train_periods) + period_idx
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            mu_a = get_state(a)['mu']
            mu_b, phi_b = get_state(b)['mu'], get_state(b)['phi']
            mu_bfav, phi_bfav = get_state(a)['mu'], get_state(a)['phi']
            if mu_a >= mu_b:
                favorite, underdog, fav_rank, dog_rank = a, b, ra, rb
            else:
                favorite, underdog, fav_rank, dog_rank = b, a, rb, ra
            mu_f, mu_u, phi_u = get_state(favorite)['mu'], get_state(underdog)['mu'], get_state(underdog)['phi']
            p = glicko_E(mu_f, mu_u, phi_u)
            won = 1 if fav_rank < dog_rank else 0
            predictions.append((p, won))
        apply_period(athlete_ranks, continuing_idx)

    return predictions


glicko_test_preds = collect_glicko_test_predictions(train_val, test, tau=0.1)
ece_glicko = print_calibration(glicko_test_preds, "Glicko-2")


# ---------------------------------------------------------------------------
# SUMMARY: test-set ECE for all five, alongside the existing validation
# numbers for direct comparison
# ---------------------------------------------------------------------------

print("\n=== Test-set ECE summary (all five models) ===")
print(f"{'Model':<16} | {'Validation ECE':>15} | {'Test ECE':>10}")
print("-" * 48)
print(f"{'Fixed K=6':<16} | {'0.0085':>15} | {ece_k6:>10.4f}")
print(f"{'Dynamic K':<16} | {'0.0165':>15} | {ece_dynk:>10.4f}")
print(f"{'Plackett-Luce':<16} | {'0.0478':>15} | {ece_pl:>10.4f}")
print(f"{'Binary IRT':<16} | {'0.0788':>15} | {ece_irt:>10.4f}")
print(f"{'Glicko-2':<16} | {'0.1329':>15} | {ece_glicko:>10.4f}")

# ---------------------------------------------------------------------------
# SEGMENT ANALYSIS EXTENSION: season / gender / field-size breakdown for
# Plackett-Luce, Binary IRT, Glicko-2 (all vs Dynamic K, matching the
# comparison partner used everywhere else) and GRM (vs its own null
# baseline, for the same scale reason as always).
#
# Uses the SAME full-pairwise cross-entropy computation as the headline
# Table 6.1 numbers (not the favourite-framed view used for calibration) -
# each individual prediction is tagged with (season, category, field_size)
# so it can be grouped afterward, rather than only summed into one total.
#
# Self-contained - reintroduces PL/IRT/Glicko-2/GRM model code again since
# the cleaned evaluation.py doesn't keep it around after the bootstrap work.
# ---------------------------------------------------------------------------

def field_size_bucket(n):
    if n <= 20:
        return 'small (<=20)'
    elif n <= 40:
        return 'medium (21-40)'
    elif n <= 60:
        return 'large (41-60)'
    else:
        return 'very large (60+)'


def summarize_segments(records):
    df = pd.DataFrame(records)
    print(f"\n  By season:")
    for season, g in df.groupby('season'):
        print(f"    {season}: {g['loss'].mean():.4f} (n={len(g):,})")
    print(f"  By gender:")
    for cat, g in df.groupby('category'):
        print(f"    {cat}: {g['loss'].mean():.4f} (n={len(g):,})")
    print(f"  By field size:")
    for bucket in ['small (<=20)', 'medium (21-40)', 'large (41-60)', 'very large (60+)']:
        g = df[df['field_size_bucket'] == bucket]
        if len(g) > 0:
            print(f"    {bucket}: {g['loss'].mean():.4f} (n={len(g):,})")


# ---------------------------------------------------------------------------
# DYNAMIC K - reference model for every comparison below
# ---------------------------------------------------------------------------

def collect_dynk_segment_records(train_val_data, test_data, k_min=4, k_max=15, c=0.6):
    all_ids = pd.concat([train_val_data, test_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}
    appearances = {a: 0 for a in all_ids}

    for (event_id, category), group in train_val_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    records = []
    for (event_id, category), group in test_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        season = gs['season'].iloc[0]
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        n = len(athlete_ranks)
        bucket = field_size_bucket(n)
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            p = expected_score(ratings[a], ratings[b])
            actual = 1 if ra < rb else 0
            loss = cross_entropy_loss(p, actual)
            records.append({'season': season, 'category': category, 'field_size_bucket': bucket, 'loss': loss})
        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    return records


print("=== Dynamic K segment breakdown (test set) ===")
dynk_segments = collect_dynk_segment_records(train_val, test)
summarize_segments(dynk_segments)


# ---------------------------------------------------------------------------
# PLACKETT-LUCE
# ---------------------------------------------------------------------------

PL_SCALE = np.log(10) / 400
PL_LEARNING_RATE = 10000


def pl_strengths(ratings, athlete_order):
    thetas = np.array([ratings[a] for a in athlete_order]) * PL_SCALE
    thetas = thetas - thetas.max()
    return np.exp(thetas)


def pl_gradient_update(ratings, athlete_order, learning_rate):
    n = len(athlete_order)
    if n < 2:
        return ratings
    w = pl_strengths(ratings, athlete_order)
    suffix_sum = np.cumsum(w[::-1])[::-1]
    inv_suffix = 1.0 / suffix_sum
    cumulative_inv_suffix = np.cumsum(inv_suffix)
    grad_rating = (1 - w * cumulative_inv_suffix) * PL_SCALE
    for i, athlete_id in enumerate(athlete_order):
        ratings[athlete_id] += learning_rate * grad_rating[i]
    return ratings


def pl_pairwise_prob(ratings, athlete_a, athlete_b):
    w = pl_strengths(ratings, [athlete_a, athlete_b])
    return w[0] / (w[0] + w[1])


def collect_pl_segment_records(train_val_data, test_data, learning_rate=PL_LEARNING_RATE):
    all_ids = pd.concat([train_val_data, test_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}

    for (event_id, category), group in train_val_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        ratings = pl_gradient_update(ratings, list(gs['athlete_id']), learning_rate)

    records = []
    for (event_id, category), group in test_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        season = gs['season'].iloc[0]
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        n = len(athlete_ranks)
        bucket = field_size_bucket(n)
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            p = pl_pairwise_prob(ratings, a, b)
            actual = 1 if ra < rb else 0
            loss = cross_entropy_loss(p, actual)
            records.append({'season': season, 'category': category, 'field_size_bucket': bucket, 'loss': loss})
        ratings = pl_gradient_update(ratings, list(gs['athlete_id']), learning_rate)

    return records


print("\n=== Plackett-Luce segment breakdown (test set) ===")
pl_segments = collect_pl_segment_records(train_val, test)
summarize_segments(pl_segments)


# ---------------------------------------------------------------------------
# BINARY IRT - per-athlete-per-round, so "field size" = round size, and
# there's no pairwise decomposition
# ---------------------------------------------------------------------------

def build_irt_data(df):
    d = df[['event_id', 'season', 'athlete_id', 'category', 'qual_tops']].copy()
    d = d.dropna(subset=['qual_tops'])
    d['topped'] = (d['qual_tops'] > 0).astype(int)
    d['round_id'] = d['event_id'].astype(str) + '_' + d['category']
    return d


def irt_update(ability, difficulty, athlete_id, round_id, actual_topped, learning_rate):
    predicted_prob = 1 / (1 + np.exp(-(ability[athlete_id] - difficulty[round_id])))
    error = actual_topped - predicted_prob
    ability[athlete_id] += learning_rate * error
    difficulty[round_id] -= learning_rate * error


def train_irt(train_data, athlete_ids, learning_rate, n_epochs):
    ability = {a: 0.0 for a in athlete_ids}
    difficulty = {r: 0.0 for r in train_data['round_id'].unique()}
    observations = list(zip(train_data['athlete_id'], train_data['round_id'], train_data['topped']))
    rng = random.Random(42)
    for epoch in range(n_epochs):
        rng.shuffle(observations)
        for athlete_id, round_id, topped in observations:
            irt_update(ability, difficulty, athlete_id, round_id, topped, learning_rate)
    return ability, difficulty


irt_test_df = build_irt_data(test)
irt_train_val_df = build_irt_data(train_val)
irt_all_ids = pd.concat([build_irt_data(train), build_irt_data(val), irt_test_df])['athlete_id'].unique()
ability_irt, difficulty_irt = train_irt(irt_train_val_df, irt_all_ids, learning_rate=0.005, n_epochs=320)

irt_records = []
for round_id, group in irt_test_df.groupby('round_id'):
    n = len(group)
    bucket = field_size_bucket(n)
    for _, row in group.iterrows():
        a = ability_irt.get(row['athlete_id'], 0.0)
        d = difficulty_irt.get(row['round_id'], 0.0)
        p = 1 / (1 + np.exp(-(a - d)))
        loss = cross_entropy_loss(p, row['topped'])
        irt_records.append({'season': row['season'], 'category': row['category'],
                             'field_size_bucket': bucket, 'loss': loss})

print("\n=== Binary IRT segment breakdown (test set) ===")
print("  NOTE: field size here = round size (athletes), not pair count - IRT predicts")
print("  per-athlete, not per-pair, so this isn't directly comparable in scale to Dynamic K's")
print("  numbers above, only in relative pattern (does loss still worsen in small fields?).")
summarize_segments(irt_records)


# ---------------------------------------------------------------------------
# GLICKO-2
# ---------------------------------------------------------------------------

GLICKO_SCALE = 173.7178
GLICKO_DEFAULT_RD = 350
GLICKO_DEFAULT_SIGMA = 0.06


def glicko_to_internal(rating, rd):
    return (rating - 1500) / GLICKO_SCALE, rd / GLICKO_SCALE


def g_glicko(phi):
    return 1 / np.sqrt(1 + 3 * phi**2 / np.pi**2)


def glicko_E(mu, mu_j, phi_j):
    return 1 / (1 + np.exp(-g_glicko(phi_j) * (mu - mu_j)))


def glicko_variance(mu, opponents_internal):
    v_inv = sum(g_glicko(phi_j)**2 * glicko_E(mu, mu_j, phi_j) * (1 - glicko_E(mu, mu_j, phi_j))
                for mu_j, phi_j in opponents_internal)
    return 1 / v_inv


def glicko_delta_sqrt_normalized(mu, opponents_internal, results, v):
    n = len(opponents_internal)
    total = sum(g_glicko(phi_j) * (s_j - glicko_E(mu, mu_j, phi_j))
                for (mu_j, phi_j), s_j in zip(opponents_internal, results))
    return v * (total / np.sqrt(n))


def glicko_volatility_update(phi, v, delta, sigma, tau=0.5, epsilon=1e-6):
    a = np.log(sigma**2)

    def f(x):
        ex = np.exp(x)
        num1 = ex * (delta**2 - phi**2 - v - ex)
        den1 = 2 * (phi**2 + v + ex)**2
        return (num1 / den1) - (x - a) / tau**2

    A = a
    if delta**2 > phi**2 + v:
        B = np.log(delta**2 - phi**2 - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        B = a - k * tau
    fA, fB = f(A), f(B)
    iterations = 0
    while abs(B - A) > epsilon:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB < 0:
            A, fA = B, fB
        else:
            fA = fA / 2
        B, fB = C, fC
        iterations += 1
        if iterations > 100:
            break
    return np.exp(A / 2), iterations


def glicko_update_period_sqrt_normalized(mu, phi, sigma, opponents_internal, results, tau=0.5):
    if len(opponents_internal) == 0:
        return mu, np.sqrt(phi**2 + sigma**2), sigma
    n = len(opponents_internal)
    v = glicko_variance(mu, opponents_internal)
    delta = glicko_delta_sqrt_normalized(mu, opponents_internal, results, v)
    new_sigma, _ = glicko_volatility_update(phi, v, delta, sigma, tau)
    phi_star = np.sqrt(phi**2 + new_sigma**2)
    new_phi = 1 / np.sqrt(1 / phi_star**2 + 1 / v)
    new_mu = mu + new_phi**2 * (sum(
        g_glicko(phi_j) * (s_j - glicko_E(mu, mu_j, phi_j))
        for (mu_j, phi_j), s_j in zip(opponents_internal, results)
    ) / np.sqrt(n))
    return new_mu, new_phi, new_sigma


def build_full_pairwise_games(athlete_ranks):
    athlete_games = {a: {'opponents': [], 'results': []} for a, _ in athlete_ranks}
    for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
        if ra == rb:
            continue
        s_a = 1 if ra < rb else 0
        athlete_games[a]['opponents'].append(b)
        athlete_games[a]['results'].append(s_a)
        athlete_games[b]['opponents'].append(a)
        athlete_games[b]['results'].append(1 - s_a)
    return athlete_games


def build_glicko_periods(df):
    return list(df.sort_values(['season', 'event_id']).groupby(['event_id', 'category'], sort=False))


def collect_glicko_segment_records(train_data, eval_data, tau=0.1):
    athlete_state = {}

    def get_state(athlete_id):
        if athlete_id not in athlete_state:
            mu, phi = glicko_to_internal(1500, GLICKO_DEFAULT_RD)
            athlete_state[athlete_id] = {'mu': mu, 'phi': phi, 'sigma': GLICKO_DEFAULT_SIGMA, 'last_period': None}
        return athlete_state[athlete_id]

    def apply_period(athlete_ranks, period_idx):
        for athlete_id, _ in athlete_ranks:
            state = get_state(athlete_id)
            if state['last_period'] is not None:
                for _ in range(period_idx - state['last_period'] - 1):
                    state['phi'] = np.sqrt(state['phi']**2 + state['sigma']**2)
        athlete_games = build_full_pairwise_games(athlete_ranks)
        new_states = {}
        for athlete_id, _ in athlete_ranks:
            state = get_state(athlete_id)
            opp_internal = [(get_state(o)['mu'], get_state(o)['phi']) for o in athlete_games[athlete_id]['opponents']]
            results = athlete_games[athlete_id]['results']
            new_states[athlete_id] = glicko_update_period_sqrt_normalized(
                state['mu'], state['phi'], state['sigma'], opp_internal, results, tau)
        for athlete_id, (nm, nph, ns) in new_states.items():
            athlete_state[athlete_id] = {'mu': nm, 'phi': nph, 'sigma': ns, 'last_period': period_idx}

    train_periods = build_glicko_periods(train_data)
    for period_idx, ((event_id, category), group) in enumerate(train_periods):
        gs = group.sort_values('rank')
        apply_period(list(zip(gs['athlete_id'], gs['rank'])), period_idx)

    records = []
    eval_periods = build_glicko_periods(eval_data)
    for period_idx, ((event_id, category), group) in enumerate(eval_periods):
        continuing_idx = len(train_periods) + period_idx
        gs = group.sort_values('rank')
        season = gs['season'].iloc[0]
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        n = len(athlete_ranks)
        bucket = field_size_bucket(n)
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            mu_a, phi_a = get_state(a)['mu'], get_state(a)['phi']
            mu_b, phi_b = get_state(b)['mu'], get_state(b)['phi']
            p = glicko_E(mu_a, mu_b, phi_b)
            actual = 1 if ra < rb else 0
            loss = cross_entropy_loss(p, actual)
            records.append({'season': season, 'category': category, 'field_size_bucket': bucket, 'loss': loss})
        apply_period(athlete_ranks, continuing_idx)

    return records


print("\n=== Glicko-2 segment breakdown (test set) ===")
glicko_segments = collect_glicko_segment_records(train_val, test, tau=0.1)
summarize_segments(glicko_segments)


# ---------------------------------------------------------------------------
# GRM (original zones-only, 7 categories) vs its own null baseline -
# same scale reason as every other GRM comparison in this dissertation
# ---------------------------------------------------------------------------

def build_grm_data(df):
    d = df[['event_id', 'season', 'athlete_id', 'category', 'qual_zones']].copy()
    d = d.dropna(subset=['qual_zones'])
    d['zones'] = d['qual_zones'].astype(int)
    d['round_id'] = d['event_id'].astype(str) + '_' + d['category']
    return d


def cap_zones(df, cap=6):
    d = df.copy()
    d['zones'] = d['zones'].clip(upper=cap)
    return d


grm_train_val = cap_zones(build_grm_data(train_val))
grm_test_df = cap_zones(build_grm_data(test))
MAX_ZONES = cap_zones(build_grm_data(train))['zones'].max()
grm_all_ids = pd.concat([grm_train_val, grm_test_df])['athlete_id'].unique()


def grm_cumulative_prob(ability, thresholds, k):
    if k <= 0:
        return 1.0
    if k > MAX_ZONES:
        return 0.0
    z = np.clip(ability - thresholds[k], -30, 30)
    return 1 / (1 + np.exp(-z))


def grm_category_prob(ability, thresholds, k):
    return grm_cumulative_prob(ability, thresholds, k) - grm_cumulative_prob(ability, thresholds, k + 1)


def grm_gradient(ability, thresholds, k):
    P_k = grm_cumulative_prob(ability, thresholds, k)
    P_k1 = grm_cumulative_prob(ability, thresholds, k + 1)
    denom = P_k - P_k1
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0 else -1e-12
    d_ability = (P_k * (1 - P_k) - P_k1 * (1 - P_k1)) / denom
    d_threshold_k = -P_k * (1 - P_k) / denom if 1 <= k <= MAX_ZONES else None
    d_threshold_k1 = P_k1 * (1 - P_k1) / denom if 1 <= (k + 1) <= MAX_ZONES else None
    return d_ability, d_threshold_k, d_threshold_k1


def init_grm_thresholds(round_ids):
    return {r: {k: v for k, v in zip(range(1, MAX_ZONES + 1), np.linspace(-2, 2, MAX_ZONES))} for r in round_ids}


def grm_update(ability, thresholds_dict, athlete_id, round_id, k, learning_rate):
    thresholds = thresholds_dict[round_id]
    d_ability, d_k, d_k1 = grm_gradient(ability[athlete_id], thresholds, k)
    ability[athlete_id] += learning_rate * d_ability
    if d_k is not None:
        thresholds[k] += learning_rate * d_k
    if d_k1 is not None:
        thresholds[k + 1] += learning_rate * d_k1


def project_thresholds(thresholds, min_gap=0.01):
    values = [thresholds[k] for k in range(1, MAX_ZONES + 1)]
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            values[i] = values[i - 1] + min_gap
    return {k: v for k, v in zip(range(1, MAX_ZONES + 1), values)}


def train_grm(train_data, athlete_ids, learning_rate, n_epochs):
    ability = {a: 0.0 for a in athlete_ids}
    thresholds_dict = init_grm_thresholds(train_data['round_id'].unique())
    observations = list(zip(train_data['athlete_id'], train_data['round_id'], train_data['zones']))
    rng = random.Random(42)
    for epoch in range(n_epochs):
        rng.shuffle(observations)
        for athlete_id, round_id, k in observations:
            grm_update(ability, thresholds_dict, athlete_id, round_id, k, learning_rate)
        for round_id in thresholds_dict:
            thresholds_dict[round_id] = project_thresholds(thresholds_dict[round_id])
    return ability, thresholds_dict


ability_grm, thresholds_grm = train_grm(grm_train_val, grm_all_ids, learning_rate=0.005, n_epochs=50)
grm_category_freqs = grm_train_val['zones'].value_counts(normalize=True)

grm_records, grm_null_records = [], []
for round_id, group in grm_test_df.groupby('round_id'):
    n = len(group)
    bucket = field_size_bucket(n)
    default_thresholds = {k: v for k, v in zip(range(1, MAX_ZONES + 1), np.linspace(-2, 2, MAX_ZONES))}
    for _, row in group.iterrows():
        a = ability_grm.get(row['athlete_id'], 0.0)
        th = thresholds_grm.get(row['round_id'], default_thresholds)
        p = grm_category_prob(a, th, row['zones'])
        loss = -np.log(max(p, 1e-15))
        grm_records.append({'season': row['season'], 'category': row['category'],
                             'field_size_bucket': bucket, 'loss': loss})

        p_null = grm_category_freqs.get(row['zones'], 1e-15)
        loss_null = -np.log(max(p_null, 1e-15))
        grm_null_records.append({'season': row['season'], 'category': row['category'],
                                  'field_size_bucket': bucket, 'loss': loss_null})

print("\n=== GRM (zones-only) segment breakdown (test set) ===")
summarize_segments(grm_records)
print("\n=== GRM null baseline segment breakdown (test set, for comparison) ===")
summarize_segments(grm_null_records)

# ---------------------------------------------------------------------------
# c-PARAMETER SWEEP for Figure 5.2 (dynamic K-factor validation curve)
#
# Your existing session logs only have a handful of anchor points for this
# sweep (c=2 -> 0.4349 at k_max=20; c=0.5 -> 0.4320; c=0.6-0.7 -> 0.4319),
# not a full curve, and they were run at k_max=20, not your final adopted
# k_max=15. This gives one clean, single sweep at the actual final
# k_min=4, k_max=15, across a wide enough range to show the whole U-shape
# properly, including the misleading boundary at the top of the range.
#
# Paste into evaluation.py (after update_ratings_dynamic, dynamic_k,
# expected_score, cross_entropy_loss are defined) and run.
# ---------------------------------------------------------------------------

def evaluate_dynamic_k_on_c(train_data, eval_data, c, k_min=4, k_max=15):
    all_ids = pd.concat([train_data, eval_data])['athlete_id'].unique()
    ratings = {a: STARTING_RATING for a in all_ids}
    appearances = {a: 0 for a in all_ids}

    for (event_id, category), group in train_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        for (a, ra), (b, rb) in combinations(athlete_ranks, 2):
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    total_loss, n = 0.0, 0
    for (event_id, category), group in eval_data.groupby(['event_id', 'category']):
        gs = group.sort_values('rank')
        athlete_ranks = list(zip(gs['athlete_id'], gs['rank']))
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            p = expected_score(ratings[a], ratings[b])
            actual = 1 if ra < rb else 0
            total_loss += cross_entropy_loss(p, actual)
            n += 1
        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings_dynamic(ratings, a, ra, b, rb, appearances, k_min, k_max, c)
        for a, _ in athlete_ranks:
            appearances[a] += 1

    return total_loss / n


print("\n=== c-parameter sweep (k_min=4, k_max=15 fixed) for Figure 5.2 ===")
c_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
for c in c_values:
    loss = evaluate_dynamic_k_on_c(train, val, c)
    print(f"  c={c}: {loss:.4f}")

# ---------------------------------------------------------------------------
# DOSE SWEEP for Figure 5.4 (IRT validation loss vs training dose)
#
# Your logs only have three isolated points confirming the dose finding
# (three different lr/epoch pairs all at dose=2.0, all giving loss 0.5384)
# plus the final adopted dose~1.6 (loss 0.5377), not a full curve. This
# does one clean sweep, fixed learning_rate=0.005, epochs varied so dose
# sweeps across a wide range, which traces the whole U-shape in one pass
# rather than needing a full 2D grid.
#
# Paste into evaluation.py, needs build_irt_data, train_irt (from the
# bootstrap_extension work) - if those aren't currently in your file,
# grab them from bootstrap_extension_log.docx or your earlier pasted
# version, since the cleaned evaluation.py dropped them for speed.
# ---------------------------------------------------------------------------

print("\n=== IRT dose sweep (learning_rate=0.005 fixed, epochs varied) for Figure 5.4 ===")

irt_train_df = build_irt_data(train)
irt_val_df = build_irt_data(val)
irt_sweep_ids = pd.concat([irt_train_df, irt_val_df])['athlete_id'].unique()

LR_FIXED = 0.005
epoch_values = [20, 40, 60, 80, 100, 140, 180, 220, 260, 320, 360, 420, 500, 600]

for epochs in epoch_values:
    ability, difficulty = train_irt(irt_train_df, irt_sweep_ids, learning_rate=LR_FIXED, n_epochs=epochs)
    total_loss, n = 0.0, 0
    for _, row in irt_val_df.iterrows():
        a = ability.get(row['athlete_id'], 0.0)
        d = difficulty.get(row['round_id'], 0.0)
        p = 1 / (1 + np.exp(-(a - d)))
        total_loss += cross_entropy_loss(p, row['topped'])
        n += 1
    dose = LR_FIXED * epochs
    print(f"  epochs={epochs:>4} (dose={dose:.2f}): {total_loss/n:.4f}")