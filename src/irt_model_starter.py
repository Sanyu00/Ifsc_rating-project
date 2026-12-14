# building the first-pass IRT (Rasch-style) model for qualification rounds.
# P(top) = 1 / (1 + exp(-(athlete_ability - round_difficulty)))
# each athlete gets one ability number, each (event, round) gets one difficulty
# number, fit from the data - this is athlete-vs-round instead of Elo's
# athlete-vs-athlete

import pandas as pd
import numpy as np
import random

elite = pd.read_csv('data/boulder_elite.csv')

# ---------------------------------------------------------------------------
# STEP 1: build the athlete-round outcome table
# ---------------------------------------------------------------------------

qual = elite[['event_id', 'season', 'athlete_id', 'category', 'qual_tops']].copy()
qual = qual.dropna(subset=['qual_tops'])
qual['topped'] = (qual['qual_tops'] > 0).astype(int)
qual['round_id'] = qual['event_id'].astype(str) + '_' + qual['category']

print(f"Total qualification rows: {len(qual):,}")
print(f"Unique athletes: {qual['athlete_id'].nunique()}")
print(f"Unique rounds: {qual['round_id'].nunique()}")
print()
print(f"Overall top rate: {qual['topped'].mean():.1%}")
print()
print(qual[['event_id', 'category', 'athlete_id', 'topped', 'round_id']].head(10))

# ---------------------------------------------------------------------------
# STEP 2: set up ability/difficulty dicts and the core Rasch formula
# ---------------------------------------------------------------------------

athlete_ids = qual['athlete_id'].unique()
round_ids = qual['round_id'].unique()

ability = {a: 0.0 for a in athlete_ids}
difficulty = {r: 0.0 for r in round_ids}


def predict_prob(athlete_id, round_id):
    # the core Rasch formula - probability this athlete tops this round
    diff = ability[athlete_id] - difficulty[round_id]
    return 1 / (1 + np.exp(-diff))


# quick sanity check before fitting anything - with everyone at 0,
# every prediction should be exactly 0.5
sample = qual.iloc[0]
p = predict_prob(sample['athlete_id'], sample['round_id'])
print(f"\nPredicted prob before fitting (should be 0.5): {p}")

# ---------------------------------------------------------------------------
# STEP 3: gradient update logic, tested on a single observation first
# ---------------------------------------------------------------------------

LEARNING_RATE = 0.05  # starting point for the in-sample/epoch-based fit


def update_one_observation(athlete_id, round_id, actual_topped, learning_rate):
    predicted_prob = predict_prob(athlete_id, round_id)
    error = actual_topped - predicted_prob
    ability[athlete_id] += learning_rate * error
    difficulty[round_id] -= learning_rate * error


print(f"Before update: ability={ability[sample['athlete_id']]}, difficulty={difficulty[sample['round_id']]}")
update_one_observation(sample['athlete_id'], sample['round_id'], sample['topped'], LEARNING_RATE)
print(f"After update: ability={ability[sample['athlete_id']]}, difficulty={difficulty[sample['round_id']]}")

# ---------------------------------------------------------------------------
# STEP 4: full in-sample fit - 20 epochs over shuffled data
# (NOTE: this version is NOT chronologically honest - it's a first pass to
# confirm the fitting mechanics work, before building the honest version below)
# ---------------------------------------------------------------------------

ability = {a: 0.0 for a in athlete_ids}
difficulty = {r: 0.0 for r in round_ids}

N_EPOCHS = 20
observations = list(zip(qual['athlete_id'], qual['round_id'], qual['topped']))
random.seed(42)

for epoch in range(N_EPOCHS):
    random.shuffle(observations)
    for athlete_id, round_id, topped in observations:
        update_one_observation(athlete_id, round_id, topped, LEARNING_RATE)

    correct = 0
    for athlete_id, round_id, topped in observations:
        predicted_prob = predict_prob(athlete_id, round_id)
        predicted_topped = 1 if predicted_prob > 0.5 else 0
        correct += int(predicted_topped == topped)
    accuracy = correct / len(observations)
    print(f"Epoch {epoch+1}/{N_EPOCHS} — training accuracy: {accuracy:.1%}")

# ---------------------------------------------------------------------------
# STEP 5: in-sample adjacent-rank accuracy (first attempt, using
# qualification_rank - kept here to show the investigation, but this
# comparison was later found to be unfair, see STEP 6)
# ---------------------------------------------------------------------------

qual_with_rank = elite[['event_id', 'season', 'athlete_id', 'category', 'qualification_rank']].copy()
qual_with_rank = qual_with_rank.dropna(subset=['qualification_rank'])
qual_with_rank['round_id'] = qual_with_rank['event_id'].astype(str) + '_' + qual_with_rank['category']

correct_adjacent = 0
total_adjacent = 0

for round_id, group in qual_with_rank.groupby('round_id'):
    group_sorted = group.sort_values('qualification_rank')
    athletes_in_order = list(zip(group_sorted['athlete_id'], group_sorted['qualification_rank']))

    for i in range(len(athletes_in_order) - 1):
        athlete_a, rank_a = athletes_in_order[i]
        athlete_b, rank_b = athletes_in_order[i + 1]
        if rank_a == rank_b:
            continue
        if athlete_a not in ability or athlete_b not in ability:
            continue
        predicted_winner_is_a = ability[athlete_a] > ability[athlete_b]
        actual_winner_is_a = rank_a < rank_b
        if predicted_winner_is_a == actual_winner_is_a:
            correct_adjacent += 1
        total_adjacent += 1

irt_adjacent_accuracy = correct_adjacent / total_adjacent
print(f"\nIRT adjacent-rank predictions evaluated: {total_adjacent:,}")
print(f"IRT adjacent-rank accuracy: {irt_adjacent_accuracy:.1%}")
print(f"Comparison: Elo 49.6%, Plackett-Luce 49.0%, IRT {irt_adjacent_accuracy:.1%}")

# ---------------------------------------------------------------------------
# STEP 6: fixed in-sample adjacent-rank accuracy - using overall event
# 'rank' (same target Elo/PL were evaluated on), not qualification_rank,
# so this is now a fair, apples-to-apples comparison (still in-sample though)
# ---------------------------------------------------------------------------

athletes_with_rank = set(qual_with_rank['athlete_id'].unique())
athletes_with_ability = set(ability.keys())
missing_from_ability = athletes_with_rank - athletes_with_ability
print(f"\nAthletes with a qualification_rank: {len(athletes_with_rank)}")
print(f"Athletes with a fitted ability: {len(athletes_with_ability)}")
print(f"Athletes with rank but NO fitted ability: {len(missing_from_ability)}")

qual_with_rank = elite[['event_id', 'season', 'athlete_id', 'category', 'rank']].copy()
qual_with_rank = qual_with_rank.dropna(subset=['rank'])
qual_with_rank['round_id'] = qual_with_rank['event_id'].astype(str) + '_' + qual_with_rank['category']

correct_adjacent = 0
total_adjacent = 0

for round_id, group in qual_with_rank.groupby('round_id'):
    group_sorted = group.sort_values('rank')
    athletes_in_order = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

    for i in range(len(athletes_in_order) - 1):
        athlete_a, rank_a = athletes_in_order[i]
        athlete_b, rank_b = athletes_in_order[i + 1]
        if rank_a == rank_b:
            continue
        if athlete_a not in ability or athlete_b not in ability:
            continue
        predicted_winner_is_a = ability[athlete_a] > ability[athlete_b]
        actual_winner_is_a = rank_a < rank_b
        if predicted_winner_is_a == actual_winner_is_a:
            correct_adjacent += 1
        total_adjacent += 1

irt_adjacent_accuracy = correct_adjacent / total_adjacent
print(f"\nIRT adjacent-rank predictions evaluated (overall rank): {total_adjacent:,}")
print(f"IRT adjacent-rank accuracy (overall rank): {irt_adjacent_accuracy:.1%}")
print(f"Comparison (all using overall event rank): Elo 49.6%, Plackett-Luce 49.0%, IRT {irt_adjacent_accuracy:.1%}")

# ---------------------------------------------------------------------------
# STEP 7: chronological (honest) single-pass fit - evaluate using only
# PAST ability before updating, same discipline as Elo/PL
# ---------------------------------------------------------------------------

qual_sorted = elite[['event_id', 'season', 'athlete_id', 'category', 'qual_tops', 'rank']].copy()
qual_sorted = qual_sorted.dropna(subset=['qual_tops', 'rank'])
qual_sorted['topped'] = (qual_sorted['qual_tops'] > 0).astype(int)
qual_sorted['round_id'] = qual_sorted['event_id'].astype(str) + '_' + qual_sorted['category']
qual_sorted = qual_sorted.sort_values(['season', 'event_id'])

ability = {a: 0.0 for a in qual_sorted['athlete_id'].unique()}
difficulty = {}

correct_adjacent = 0
total_adjacent = 0

for round_id, group in qual_sorted.groupby('round_id', sort=False):
    if round_id not in difficulty:
        difficulty[round_id] = 0.0

    group_sorted = group.sort_values('rank')
    athletes_in_order = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

    for i in range(len(athletes_in_order) - 1):
        athlete_a, rank_a = athletes_in_order[i]
        athlete_b, rank_b = athletes_in_order[i + 1]
        if rank_a == rank_b:
            continue
        predicted_winner_is_a = ability[athlete_a] > ability[athlete_b]
        actual_winner_is_a = rank_a < rank_b
        if predicted_winner_is_a == actual_winner_is_a:
            correct_adjacent += 1
        total_adjacent += 1

    for athlete_id, topped in zip(group['athlete_id'], group['topped']):
        update_one_observation(athlete_id, round_id, topped, LEARNING_RATE)

chronological_accuracy = correct_adjacent / total_adjacent
print(f"\nChronological IRT adjacent-rank predictions evaluated: {total_adjacent:,}")
print(f"Chronological IRT adjacent-rank accuracy: {chronological_accuracy:.1%}")
print(f"Comparison — Elo: 49.6%, Plackett-Luce: 49.0%, IRT (in-sample): 52.6%, IRT (chronological): {chronological_accuracy:.1%}")

# ---------------------------------------------------------------------------
# STEP 8: learning rate sweep for the chronological (single-pass online) fit
# ---------------------------------------------------------------------------

def run_chronological_irt(learning_rate):
    ability = {a: 0.0 for a in qual_sorted['athlete_id'].unique()}
    difficulty = {}
    correct_adjacent = 0
    total_adjacent = 0

    for round_id, group in qual_sorted.groupby('round_id', sort=False):
        if round_id not in difficulty:
            difficulty[round_id] = 0.0

        group_sorted = group.sort_values('rank')
        athletes_in_order = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

        for i in range(len(athletes_in_order) - 1):
            athlete_a, rank_a = athletes_in_order[i]
            athlete_b, rank_b = athletes_in_order[i + 1]
            if rank_a == rank_b:
                continue
            predicted_winner_is_a = ability[athlete_a] > ability[athlete_b]
            actual_winner_is_a = rank_a < rank_b
            if predicted_winner_is_a == actual_winner_is_a:
                correct_adjacent += 1
            total_adjacent += 1

        for athlete_id, topped in zip(group['athlete_id'], group['topped']):
            predicted_prob = 1 / (1 + np.exp(-(ability[athlete_id] - difficulty[round_id])))
            error = topped - predicted_prob
            ability[athlete_id] += learning_rate * error
            difficulty[round_id] -= learning_rate * error

    return correct_adjacent / total_adjacent


print("\n=== Chronological IRT learning rate sweep ===")
for lr in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
    acc = run_chronological_irt(lr)
    print(f"  learning_rate={lr}: adjacent-rank accuracy = {acc:.1%}")

# ---------------------------------------------------------------------------
# STEP 9: periodic batch refit - refit over all data-so-far (multiple
# epochs) at each season boundary, freeze, predict next season, repeat.
# never touches future seasons when fitting.
# ---------------------------------------------------------------------------

def run_batch_refit_irt(learning_rate, epochs_per_refit):
    seasons = sorted(qual_sorted['season'].unique())

    ability = {a: 0.0 for a in qual_sorted['athlete_id'].unique()}
    difficulty = {r: 0.0 for r in qual_sorted['round_id'].unique()}

    correct_adjacent = 0
    total_adjacent = 0

    for season in seasons:
        # evaluate this season using ability fit only on PRIOR seasons
        this_season = qual_sorted[qual_sorted['season'] == season]

        for round_id, group in this_season.groupby('round_id', sort=False):
            group_sorted = group.sort_values('rank')
            athletes_in_order = list(zip(group_sorted['athlete_id'], group_sorted['rank']))

            for i in range(len(athletes_in_order) - 1):
                athlete_a, rank_a = athletes_in_order[i]
                athlete_b, rank_b = athletes_in_order[i + 1]
                if rank_a == rank_b:
                    continue
                predicted_winner_is_a = ability[athlete_a] > ability[athlete_b]
                actual_winner_is_a = rank_a < rank_b
                if predicted_winner_is_a == actual_winner_is_a:
                    correct_adjacent += 1
                total_adjacent += 1

        # refit using all data up to and including this season
        training_data = qual_sorted[qual_sorted['season'] <= season]
        obs = list(zip(training_data['athlete_id'], training_data['round_id'], training_data['topped']))

        for epoch in range(epochs_per_refit):
            random.shuffle(obs)
            for athlete_id, round_id, topped in obs:
                predicted_prob = 1 / (1 + np.exp(-(ability[athlete_id] - difficulty[round_id])))
                error = topped - predicted_prob
                ability[athlete_id] += learning_rate * error
                difficulty[round_id] -= learning_rate * error

    return correct_adjacent / total_adjacent


print("\n=== Batch refit IRT (refitting at each season boundary) ===")
acc = run_batch_refit_irt(learning_rate=0.05, epochs_per_refit=20)
print(f"Batch refit IRT adjacent-rank accuracy: {acc:.1%}")
print(f"Final comparison — Elo: 49.6%, Plackett-Luce: 49.0%, IRT (single-pass online): 48.7%, IRT (batch refit): {acc:.1%}")

# ---------------------------------------------------------------------------
# STEP 10: testing the overfitting theory - does reducing epochs per
# refit help? if accuracy is highest at LOW epoch counts and gets worse
# as epochs increase, that confirms repeated refitting is overfitting
# early, small, noisy seasons
# ---------------------------------------------------------------------------

print("\n=== Epochs-per-refit sweep ===")
for epochs in [1, 3, 5, 10, 20]:
    acc = run_batch_refit_irt(learning_rate=0.05, epochs_per_refit=epochs)
    print(f"  epochs_per_refit={epochs}: adjacent-rank accuracy = {acc:.1%}")
