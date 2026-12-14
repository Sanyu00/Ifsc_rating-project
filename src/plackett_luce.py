# Moving from Elo (built on pairwise decomposition of a full ranking, which
# needed increasingly awkward patches - a dynamic K-factor, then a cap, then
# field-size normalization, none of which fully worked) to Plackett-Luce,
# which is built to handle a full N-athlete ranking directly. No pairwise
# decomposition, no field-size normalization hack - the model naturally
# accounts for how many athletes are still "in contention" at each step.
#
# THE MODEL: each athlete has a strength w_i > 0. We keep storing it as a
# rating on the familiar Elo-like scale and convert: w_i = exp(rating_i *
# ln(10)/400), so a 400-point gap still means "10x more likely to win" the
# way it did under Elo - same intuition, different mechanics. The probability
# of an observed finishing order (best to worst) is the product, over each
# place in turn, of "the athlete who actually finished there, out of
# everyone still left to be placed":
#
#   P(order) = prod_{k=1}^{N-1}  w_(k) / (w_(k) + w_(k+1) + ... + w_(N))
#
# where w_(k) is the strength of whoever finished in place k. Note the
# denominator shrinks as places are filled - this is precisely the effect
# we were trying to bolt on manually with field-size normalization, except
# here it falls straight out of the model instead of needing to be guessed.
#
# UPDATING RATINGS: after each event, take one step of gradient ascent on
# that event's log-likelihood - nudge each athlete's rating in the direction
# that would have made the observed result more likely under the model. This
# is the principled version of what Elo's update rule informally approximates.
#
# This is a first pass with LEARNING_RATE left untuned. Rather than guess one
# value and iterate round-trip by round-trip, this version sweeps several
# candidate learning rates in one run and prints all four metrics for each,
# so the right order of magnitude can be picked from a single execution.

import pandas as pd
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr

elite = pd.read_csv('data/boulder_elite.csv')
elite = elite.sort_values(['season', 'event_id'])

STARTING_RATING = 1500
SCALE = np.log(10) / 400   # converts one Elo-style rating point to PL log-strength
LEARNING_RATES_TO_TRY = [5000, 6000, 7000, 8000, 9000, 10000, 12000]


# ---------------------------------------------------------------------------
# Elo helpers - copied in from elo_baseline.py so this file is self-contained
# and can run the field-size comparison test against Plackett-Luce below.
# K is hardcoded to 32 here (matches the original baseline) rather than using
# a variable, again just to keep this file standalone.
# ---------------------------------------------------------------------------

def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_ratings(ratings, athlete_a, rank_a, athlete_b, rank_b):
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
    ratings[athlete_a] = rating_a + 32 * (actual_a - expected_a)
    ratings[athlete_b] = rating_b + 32 * (actual_b - expected_b)
    return ratings


def strengths(ratings, athlete_order):
    # athlete_order: best-to-worst list of athlete ids for this event
    thetas = np.array([ratings[a] for a in athlete_order]) * SCALE
    thetas = thetas - thetas.max()   # numerical stability only - doesn't change probabilities
    return np.exp(thetas)


def pl_gradient_update(ratings, athlete_order, learning_rate):
    # one step of gradient ascent on this event's Plackett-Luce log-likelihood
    n = len(athlete_order)
    if n < 2:
        return ratings

    w = strengths(ratings, athlete_order)

    # suffix_sum[k] = combined strength of everyone still "in the running" at
    # step k, i.e. everyone finishing in place k or worse (0-indexed)
    suffix_sum = np.cumsum(w[::-1])[::-1]

    inv_suffix = 1.0 / suffix_sum
    cumulative_inv_suffix = np.cumsum(inv_suffix)  # running sum of 1/S_k up to each position

    # dL/drating_i = [1 - w_i * cumulative_inv_suffix_i] * SCALE  (derivation: standard
    # Plackett-Luce MLE gradient, chain-ruled from strength to rating scale)
    grad_rating = (1 - w * cumulative_inv_suffix) * SCALE

    for i, athlete_id in enumerate(athlete_order):
        ratings[athlete_id] += learning_rate * grad_rating[i]

    return ratings


all_athlete_ids = elite['athlete_id'].unique()
elite_sorted = elite.sort_values(['season', 'event_id'])
grouped = elite_sorted.groupby(['event_id', 'category'])  # men's/women's fix carried over

# ---------------------------------------------------------------------------
# Quick sanity check on one event, at the smallest and largest candidate
# rates, so the printed magnitudes can be sanity-checked before the full sweep
# ---------------------------------------------------------------------------
sample_event = elite[(elite['event_id'] == 468) & (elite['category'] == 'men')].sort_values('rank')
sample_order = list(sample_event['athlete_id'])
print("Sample event 468 (men), first 5 finishers:", sample_order[:5])
for rate in (LEARNING_RATES_TO_TRY[0], LEARNING_RATES_TO_TRY[-1]):
    sample_ratings = {a: STARTING_RATING for a in all_athlete_ids}
    sample_ratings = pl_gradient_update(sample_ratings, sample_order, rate)
    print(f"  rate={rate}: ratings after ->", {a: round(sample_ratings[a], 1) for a in sample_order[:5]})
print()

# ---------------------------------------------------------------------------
# TEST 1: do larger fields really generate disproportionately more pairs?
# just arithmetic - no model involved yet, just confirming the premise of
# the theory before testing whether it actually affects accuracy
# ---------------------------------------------------------------------------

field_sizes = elite_sorted.groupby(['event_id', 'category']).size()
pairs_per_event = field_sizes * (field_sizes - 1) / 2

print("=== Field size check ===")
print("Field size distribution:")
print(field_sizes.describe())
print()
print(f"Total pairs across all events: {pairs_per_event.sum():,.0f}")
print()

median_size = field_sizes.median()
small_events = field_sizes[field_sizes <= median_size]
large_events = field_sizes[field_sizes > median_size]

small_pairs = (small_events * (small_events - 1) / 2).sum()
large_pairs = (large_events * (large_events - 1) / 2).sum()

print(f"Events with field size <= median ({median_size}): {len(small_events)} events, {small_pairs:,.0f} pairs")
print(f"Events with field size > median ({median_size}): {len(large_events)} events, {large_pairs:,.0f} pairs")
print(f"Share of all pairs coming from the larger half of events: {large_pairs/(small_pairs+large_pairs):.1%}")
print()


# ---------------------------------------------------------------------------
# TEST 2: does each model's accuracy actually degrade in large fields, and
# does Plackett-Luce degrade MORE than Elo does? this is the real test of
# the "PL's gradient signal gets diluted in big fields" theory
# ---------------------------------------------------------------------------

def evaluate_by_field_size(ratings, is_pl=False, learning_rate=None):
    accuracy_by_bucket = {}  # bucket -> [correct, total]

    for (event_id, category), group in grouped:
        group_sorted = group.sort_values('rank')
        athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))
        n = len(athlete_ranks)

        if n <= 20:
            bucket = 'small (<=20)'
        elif n <= 40:
            bucket = 'medium (21-40)'
        elif n <= 60:
            bucket = 'large (41-60)'
        else:
            bucket = 'very large (60+)'

        if bucket not in accuracy_by_bucket:
            accuracy_by_bucket[bucket] = [0, 0]

        pairs = list(combinations(athlete_ranks, 2))
        for (athlete_a, rank_a), (athlete_b, rank_b) in pairs:
            if rank_a == rank_b:
                continue
            predicted_winner_is_a = ratings[athlete_a] > ratings[athlete_b]
            actual_winner_is_a = rank_a < rank_b
            correct = int(predicted_winner_is_a == actual_winner_is_a)
            accuracy_by_bucket[bucket][0] += correct
            accuracy_by_bucket[bucket][1] += 1

        if is_pl:
            athlete_order = [a for a, _ in athlete_ranks]
            ratings = pl_gradient_update(ratings, athlete_order, learning_rate)
        else:
            for (a, ra), (b, rb) in pairs:
                if ra != rb:
                    ratings = update_ratings(ratings, a, ra, b, rb)

    return accuracy_by_bucket


print("=== Accuracy by field size: Elo vs Plackett-Luce ===")

elo_ratings = {a: STARTING_RATING for a in all_athlete_ids}
elo_buckets = evaluate_by_field_size(elo_ratings, is_pl=False)

pl_ratings = {a: STARTING_RATING for a in all_athlete_ids}
pl_buckets = evaluate_by_field_size(pl_ratings, is_pl=True, learning_rate=9000)

print(f"{'Field size':>18} | {'Elo acc':>8} | {'Elo n':>7} | {'PL acc':>8} | {'PL n':>7}")
print("-" * 60)
for bucket in ['small (<=20)', 'medium (21-40)', 'large (41-60)', 'very large (60+)']:
    if bucket in elo_buckets and bucket in pl_buckets:
        ec, et = elo_buckets[bucket]
        pc, pt = pl_buckets[bucket]
        print(f"{bucket:>18} | {ec/et:>7.1%} | {et:>7,} | {pc/pt:>7.1%} | {pt:>7,}")
print()


# ---------------------------------------------------------------------------
# Full run for one learning rate: same four metrics as the Elo scripts
# ---------------------------------------------------------------------------

def run_full_evaluation(learning_rate):
    ratings = {athlete_id: STARTING_RATING for athlete_id in all_athlete_ids}
    appearances_so_far = {athlete_id: 0 for athlete_id in all_athlete_ids}

    correct_predictions = 0
    total_predictions = 0
    correct_adjacent = 0
    total_adjacent = 0
    results_by_experience = {'both_veteran': [0, 0], 'involves_low_exp': [0, 0]}
    event_correlations = []

    for (event_id, category), group in grouped:
        group_sorted = group.sort_values('rank')
        athlete_ranks = list(zip(group_sorted['athlete_id'], group_sorted['rank']))
        athlete_order = [a for a, _ in athlete_ranks]
        n = len(athlete_ranks)

        for i in range(n):
            for j in range(i + 1, n):
                athlete_a, rank_a = athlete_ranks[i]
                athlete_b, rank_b = athlete_ranks[j]
                if rank_a == rank_b:
                    continue
                predicted_winner_is_a = ratings[athlete_a] > ratings[athlete_b]
                actual_winner_is_a = rank_a < rank_b
                if predicted_winner_is_a == actual_winner_is_a:
                    correct_predictions += 1
                total_predictions += 1

        for i in range(n - 1):
            athlete_a, rank_a = athlete_ranks[i]
            athlete_b, rank_b = athlete_ranks[i + 1]
            if rank_a == rank_b:
                continue
            predicted_winner_is_a = ratings[athlete_a] > ratings[athlete_b]
            actual_winner_is_a = rank_a < rank_b
            correct = int(predicted_winner_is_a == actual_winner_is_a)
            correct_adjacent += correct
            total_adjacent += 1
            low_exp = (appearances_so_far[athlete_a] <= 3) or (appearances_so_far[athlete_b] <= 3)
            key = 'involves_low_exp' if low_exp else 'both_veteran'
            results_by_experience[key][0] += correct
            results_by_experience[key][1] += 1

        if n >= 5:
            pre_event_ratings = [ratings[a] for a, _ in athlete_ranks]
            actual_ranks = [r for _, r in athlete_ranks]
            corr, _ = spearmanr(pre_event_ratings, actual_ranks)
            if not pd.isna(corr):
                event_correlations.append(-corr)

        ratings = pl_gradient_update(ratings, athlete_order, learning_rate)
        for athlete_id in athlete_order:
            appearances_so_far[athlete_id] += 1

    return {
        'accuracy': correct_predictions / total_predictions,
        'adjacent_accuracy': correct_adjacent / total_adjacent,
        'both_veteran': results_by_experience['both_veteran'],
        'involves_low_exp': results_by_experience['involves_low_exp'],
        'mean_corr': np.mean(event_correlations),
        'median_corr': np.median(event_correlations),
    }


print("=== Plackett-Luce learning rate sweep ===")
print(f"{'Rate':>8} | {'Overall':>8} | {'Adjacent':>9} | {'Veteran':>8} | {'LowExp':>8} | {'MeanCorr':>9} | {'MedCorr':>8}")
print("-" * 76)
print(f"{'baseline':>8} | {'88.5%':>8} | {'49.6%':>9} | {'52.0%':>8} | {'41.7%':>8} | {'0.655':>9} | {'0.709':>8}")
print("-" * 76)

for rate in LEARNING_RATES_TO_TRY:
    m = run_full_evaluation(rate)
    vet_correct, vet_total = m['both_veteran']
    low_correct, low_total = m['involves_low_exp']
    vet_pct = vet_correct / vet_total if vet_total else float('nan')
    low_pct = low_correct / low_total if low_total else float('nan')
    print(f"{rate:>8} | {m['accuracy']:>7.1%} | {m['adjacent_accuracy']:>8.1%} | "
          f"{vet_pct:>7.1%} | {low_pct:>7.1%} | {m['mean_corr']:>9.3f} | {m['median_corr']:>8.3f}")
