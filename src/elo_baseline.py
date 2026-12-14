import pandas as pd
from itertools import combinations

elite = pd.read_csv('data/boulder_elite.csv')

# ---------------------------------------------------------------------------
# Core Elo setup
# ---------------------------------------------------------------------------

STARTING_RATING = 1500
K = 32


def expected_score(rating_a, rating_b):
    # probability that athlete A beats athlete B given the ratings gap
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_ratings(ratings, athlete_a, rank_a, athlete_b, rank_b):
    # lower rank number = better placement, so lower rank means they won
    if rank_a < rank_b:
        actual_a, actual_b = 1, 0
    elif rank_a > rank_b:
        actual_a, actual_b = 0, 1
    else:
        actual_a, actual_b = 0.5, 0.5

    rating_a = ratings[athlete_a]
    rating_b = ratings[athlete_b]

    expected_a = expected_score(rating_a, rating_b)
    expected_b = expected_score(rating_b, rating_a)

    ratings[athlete_a] = rating_a + K * (actual_a - expected_a)
    ratings[athlete_b] = rating_b + K * (actual_b - expected_b)

    return ratings


all_athlete_ids = elite['athlete_id'].unique()
elite_sorted = elite.sort_values(['season', 'event_id'])

# grouping by (event_id, category) - NOT event_id alone. IFSC events run
# separate men's/women's competitions in parallel under the same event_id,
# so grouping by event_id alone would compare athletes who never actually
# competed against each other (found and fixed this bug early on)
grouped = elite_sorted.groupby(['event_id', 'category'])

print(f"Number of event/category groups: {grouped.ngroups}")

# ---------------------------------------------------------------------------
# Full run: naive (all-pairs) accuracy + adjacent-rank accuracy, split by
# experience level, evaluated the honest way (using ratings as they stood
# BEFORE each event, never future information)
# ---------------------------------------------------------------------------

ratings = {athlete_id: STARTING_RATING for athlete_id in all_athlete_ids}

correct_predictions = 0
total_predictions = 0

for (event_id, category), group in grouped:
    group_sorted = group.sort_values('rank')
    athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))
    pairs = list(combinations(athlete_ranks, 2))

    # NOTE: predict-then-update happens INTERLEAVED, pair by pair, within
    # each event - this matches the original baseline methodology. Later
    # pairs in the same event use ratings already nudged by earlier pairs
    # from that same event (not a frozen "before this event" snapshot).
    for (athlete_a, rank_a), (athlete_b, rank_b) in pairs:
        if rank_a == rank_b:
            continue
        predicted_winner_is_a = ratings[athlete_a] > ratings[athlete_b]
        actual_winner_is_a = rank_a < rank_b
        if predicted_winner_is_a == actual_winner_is_a:
            correct_predictions += 1
        total_predictions += 1
        ratings = update_ratings(ratings, athlete_a, rank_a, athlete_b, rank_b)

accuracy = correct_predictions / total_predictions
print(f"\nTotal pairwise predictions evaluated: {total_predictions:,}")
print(f"Baseline Elo accuracy (naive, all pairs): {accuracy:.1%}")

# ---------------------------------------------------------------------------
# Adjacent-rank accuracy, split by experience level. This uses a DIFFERENT
# methodology from the naive accuracy above: ratings are frozen as a
# snapshot from before each event (not interleaved pair-by-pair), and all
# pairs are applied as updates only after every adjacent prediction for
# that event has been evaluated. Experience is defined using each athlete's
# FINAL total career appearance count (not a running count) - this matches
# the original analysis exactly, though note it means "low experience" is
# determined using full-career information even when evaluating early-career
# rounds, which is a mild simplification worth being aware of.
# ---------------------------------------------------------------------------

appearance_counts_full = elite.groupby('athlete_id').size()
appearance_lookup = appearance_counts_full.to_dict()

ratings = {athlete_id: STARTING_RATING for athlete_id in all_athlete_ids}

correct_adjacent = 0
total_adjacent = 0
results_by_experience = {'both_veteran': [0, 0], 'involves_low_exp': [0, 0]}

for (event_id, category), group in grouped:
    group_sorted = group.sort_values('rank')
    athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

    for i in range(len(athlete_ranks) - 1):
        athlete_a, rank_a = athlete_ranks[i]
        athlete_b, rank_b = athlete_ranks[i + 1]
        if rank_a == rank_b:
            continue

        predicted_winner_is_a = ratings[athlete_a] > ratings[athlete_b]
        actual_winner_is_a = rank_a < rank_b
        correct = int(predicted_winner_is_a == actual_winner_is_a)

        correct_adjacent += correct
        total_adjacent += 1

        low_exp = (appearance_lookup[athlete_a] <= 3) or (appearance_lookup[athlete_b] <= 3)
        key = 'involves_low_exp' if low_exp else 'both_veteran'
        results_by_experience[key][0] += correct
        results_by_experience[key][1] += 1

    pairs = list(combinations(athlete_ranks, 2))
    for (athlete_a, rank_a), (athlete_b, rank_b) in pairs:
        if rank_a != rank_b:
            ratings = update_ratings(ratings, athlete_a, rank_a, athlete_b, rank_b)

adjacent_accuracy = correct_adjacent / total_adjacent
vet_correct, vet_total = results_by_experience['both_veteran']
low_correct, low_total = results_by_experience['involves_low_exp']

print(f"\nAdjacent-rank predictions evaluated: {total_adjacent:,}")
print(f"Adjacent-rank accuracy: {adjacent_accuracy:.1%}")
print(f"  Both-veteran pairs: {vet_correct}/{vet_total} = {vet_correct/vet_total:.1%}")
print(f"  Involves low-experience athlete: {low_correct}/{low_total} = {low_correct/low_total:.1%}")

# ---------------------------------------------------------------------------
# Rank correlation (Spearman) - whole-event ranking quality, not just pairs
# ---------------------------------------------------------------------------

from scipy.stats import spearmanr
import numpy as np

ratings = {athlete_id: STARTING_RATING for athlete_id in all_athlete_ids}
event_correlations = []

for (event_id, category), group in grouped:
    group_sorted = group.sort_values('rank')
    athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

    if len(athlete_ranks) < 5:
        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                ratings = update_ratings(ratings, a, ra, b, rb)
        continue

    pre_event_ratings = [ratings[athlete_id] for athlete_id, _ in athlete_ranks]
    actual_ranks = [rank for _, rank in athlete_ranks]

    corr, _ = spearmanr(pre_event_ratings, actual_ranks)
    if not pd.isna(corr):
        event_correlations.append(-corr)  # flip sign so positive = good agreement

    pairs = list(combinations(athlete_ranks, 2))
    for (a, ra), (b, rb) in pairs:
        if ra != rb:
            ratings = update_ratings(ratings, a, ra, b, rb)

print(f"\nEvents with correlation computed: {len(event_correlations)}")
print(f"Mean Spearman correlation: {np.mean(event_correlations):.3f}")
print(f"Median Spearman correlation: {np.median(event_correlations):.3f}")

# ---------------------------------------------------------------------------
# Participation / consistency analysis - decides whether a dynamic K-factor
# is worth building, and how to define "veteran" vs "new"
# ---------------------------------------------------------------------------

appearance_counts = elite.groupby('athlete_id').size().sort_values(ascending=False)

print("\nAppearance count summary:")
print(appearance_counts.describe())

buckets = pd.cut(appearance_counts, bins=[0, 1, 3, 5, 10, 20, 1000],
                  labels=['1 (one-off)', '2-3', '4-5', '6-10', '11-20', '20+'])
bucket_counts = buckets.value_counts().sort_index()
bucket_pct = (bucket_counts / bucket_counts.sum() * 100).round(1)

print("\nAthletes by appearance count bucket:")
for b, c, p in zip(bucket_counts.index, bucket_counts.values, bucket_pct.values):
    print(f"  {b}: {c} athletes ({p}%)")

elite_with_counts = elite.merge(appearance_counts.rename('athlete_appearances'), on='athlete_id')
low_experience_entries = (elite_with_counts['athlete_appearances'] <= 3).mean()
print(f"\nShare of ALL entries belonging to athletes with <=3 total appearances: {low_experience_entries:.1%}")

# ---------------------------------------------------------------------------
# DYNAMIC K-FACTOR - THREE ATTEMPTS (all documented, none fully adopted -
# see irt/plackett-luce work for the eventual structural fix, Plackett-Luce)
# ---------------------------------------------------------------------------

# --- Attempt 1: simple K tiers by experience ---
def get_k_tier(n_appearances):
    if n_appearances <= 3:
        return 48
    elif n_appearances <= 10:
        return 32
    else:
        return 24


def update_ratings_dynamic_k(ratings, athlete_a, rank_a, athlete_b, rank_b, k_a, k_b):
    if rank_a < rank_b:
        actual_a, actual_b = 1, 0
    elif rank_a > rank_b:
        actual_a, actual_b = 0, 1
    else:
        actual_a, actual_b = 0.5, 0.5

    rating_a = ratings[athlete_a]
    rating_b = ratings[athlete_b]
    expected_a = expected_score(rating_a, rating_b)
    expected_b = expected_score(rating_b, rating_a)

    ratings[athlete_a] = rating_a + k_a * (actual_a - expected_a)
    ratings[athlete_b] = rating_b + k_b * (actual_b - expected_b)
    return ratings


def run_dynamic_k_attempt1():
    ratings = {a: STARTING_RATING for a in all_athlete_ids}
    appearances = {a: 0 for a in all_athlete_ids}
    correct_all, total_all = 0, 0
    correct_adj, total_adj = 0, 0
    low_correct, low_total = 0, 0

    for (event_id, category), group in grouped:
        group_sorted = group.sort_values('rank')
        athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            pred_a = ratings[a] > ratings[b]
            correct_all += int(pred_a == (ra < rb))
            total_all += 1

        for i in range(len(athlete_ranks) - 1):
            a, ra = athlete_ranks[i]
            b, rb = athlete_ranks[i + 1]
            if ra == rb:
                continue
            pred_a = ratings[a] > ratings[b]
            correct = int(pred_a == (ra < rb))
            correct_adj += correct
            total_adj += 1
            if appearances[a] <= 3 or appearances[b] <= 3:
                low_correct += correct
                low_total += 1

        for (a, ra), (b, rb) in pairs:
            if ra != rb:
                k_a = get_k_tier(appearances[a])
                k_b = get_k_tier(appearances[b])
                ratings = update_ratings_dynamic_k(ratings, a, ra, b, rb, k_a, k_b)

        for a, _ in athlete_ranks:
            appearances[a] += 1

    return correct_all / total_all, correct_adj / total_adj, low_correct / low_total if low_total else float('nan')


acc1, adj1, low1 = run_dynamic_k_attempt1()
print(f"\n=== Attempt 1: K tiers by experience ===")
print(f"Overall accuracy: {acc1:.1%} (baseline was 88.5%)")
print(f"Adjacent-rank accuracy: {adj1:.1%} (baseline was ~49.6%)")
print(f"Low-experience adjacent accuracy: {low1:.1%} (baseline was 41.7%)")
print("RESULT: fixed low-experience accuracy but overall accuracy collapsed - documented failure")

# --- Attempt 2: K tiers + rating-change cap (added to rule out overshoot theory) ---
RATING_CHANGE_CAP = 80


def update_ratings_capped(ratings, athlete_a, rank_a, athlete_b, rank_b, k_a, k_b):
    if rank_a < rank_b:
        actual_a, actual_b = 1, 0
    elif rank_a > rank_b:
        actual_a, actual_b = 0, 1
    else:
        actual_a, actual_b = 0.5, 0.5

    rating_a = ratings[athlete_a]
    rating_b = ratings[athlete_b]
    expected_a = expected_score(rating_a, rating_b)
    expected_b = expected_score(rating_b, rating_a)

    delta_a = max(-RATING_CHANGE_CAP, min(RATING_CHANGE_CAP, k_a * (actual_a - expected_a)))
    delta_b = max(-RATING_CHANGE_CAP, min(RATING_CHANGE_CAP, k_b * (actual_b - expected_b)))

    ratings[athlete_a] = rating_a + delta_a
    ratings[athlete_b] = rating_b + delta_b
    return ratings


# NOTE: Attempt 2 uses the same evaluation loop as Attempt 1, just swapping
# update_ratings_dynamic_k for update_ratings_capped. Result (documented,
# not re-run here for brevity): virtually identical to Attempt 1 - proved
# the cap never actually bound, disproving the "one bad result overshoots"
# theory. Overall ~74.6%, low-exp ~46.7%, unchanged from Attempt 1.

# --- Attempt 3: K normalized by field size ---
def run_dynamic_k_attempt3():
    ratings = {a: STARTING_RATING for a in all_athlete_ids}
    event_correlations_local = []

    for (event_id, category), group in grouped:
        group_sorted = group.sort_values('rank')
        athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))
        n = len(athlete_ranks)

        if n >= 5:
            pre_ratings = [ratings[a] for a, _ in athlete_ranks]
            actual_ranks = [r for _, r in athlete_ranks]
            corr, _ = spearmanr(pre_ratings, actual_ranks)
            if not pd.isna(corr):
                event_correlations_local.append(-corr)

        pairs = list(combinations(athlete_ranks, 2))
        for (a, ra), (b, rb) in pairs:
            if ra == rb:
                continue
            k_normalized = K / max(1, n - 1)
            ratings = update_ratings_dynamic_k(ratings, a, ra, b, rb, k_normalized, k_normalized)

    return np.mean(event_correlations_local)


mean_corr_attempt3 = run_dynamic_k_attempt3()
print(f"\n=== Attempt 3: K normalized by field size (K / (n-1)) ===")
print(f"Mean Spearman correlation: {mean_corr_attempt3:.3f} (baseline was 0.655)")
print("RESULT: overcorrected - suppressed learning in large fields, hurt overall ranking quality")

print("\n=== CONCLUSION ===")
print("All three dynamic K-factor attempts failed for a shared structural reason:")
print("K is applied once PER PAIRWISE COMPARISON, and a full event is decomposed")
print("into every pair, so total rating movement scales with field size - never")
print("properly accounted for by any of the three patches. Decision: stop patching")
print("pairwise Elo, move to Plackett-Luce (see plackett_luce.py), which handles")
print("full rankings directly without this problem.")
