# ---------------------------------------------------------------------------
# bootstrap_utils.py
#
# WHY THIS FILE EXISTS: bootstrap_significance_log.docx already worked out
# the right methodology (event-level resampling, not pair-level - because
# the 207,361 pairwise predictions are really just 98 events pairwise-
# decomposed, and treating each pair as independent would understate
# uncertainty). That methodology was written directly into evaluation.py
# as one-off code for the three Elo variants. This file just lifts the same
# two ideas - individual CI, and paired CI - out into functions that don't
# care which model produced the numbers. Elo, PL, IRT, Glicko-2 all end up
# needing the exact same two computations; no reason to write it five times.
#
# THE ONLY THING EVERY MODEL NEEDS TO PROVIDE: a dict shaped exactly like
# the one dynamic_k_per_event() already returns:
#
#   per_event_results = {
#       (event_id, category): {'loss_sum': <float>, 'count': <int>},
#       ...
#   }
#
# i.e. for every test event, the SUM of cross-entropy loss across all its
# pairwise predictions, and how many pairwise predictions went into that
# sum. That's it - if your model's evaluation loop already computes overall
# test loss, it almost certainly already computes this per-event, you just
# need to keep it instead of throwing it away after summing.
# ---------------------------------------------------------------------------

import numpy as np


def event_level_bootstrap_ci(per_event_results, n_resamples=2000, seed=42, label=""):
    """
    Individual-model confidence interval (Section 3 of bootstrap_significance_log.docx).

    Resamples the SET OF EVENTS with replacement (not the individual pairwise
    predictions - that would be pseudo-replication, since one 130-athlete
    field contributes thousands of correlated pairs from a single result).
    For each resample, recomputes overall test loss just from those events.

    Returns (point_estimate, ci_low, ci_high) and prints a summary line in
    the same format as the existing Elo table, so you can drop this
    straight into a results table alongside Fixed K=32 / K=6 / Dynamic K.
    """
    rng = np.random.RandomState(seed)
    event_keys = list(per_event_results.keys())
    n_events = len(event_keys)

    point_estimate = (sum(v['loss_sum'] for v in per_event_results.values())
                       / sum(v['count'] for v in per_event_results.values()))

    resampled_losses = np.empty(n_resamples)
    for i in range(n_resamples):
        sample_idx = rng.randint(0, n_events, size=n_events)
        sample_keys = [event_keys[j] for j in sample_idx]
        loss_sum = sum(per_event_results[k]['loss_sum'] for k in sample_keys)
        count = sum(per_event_results[k]['count'] for k in sample_keys)
        resampled_losses[i] = loss_sum / count

    ci_low, ci_high = np.percentile(resampled_losses, [2.5, 97.5])

    if label:
        print(f"{label:>20} | test loss = {point_estimate:.4f} | 95% CI = [{ci_low:.4f}, {ci_high:.4f}]")

    return point_estimate, ci_low, ci_high


def paired_bootstrap_comparison(per_event_results_a, per_event_results_b,
                                 n_resamples=2000, seed=42,
                                 label_a="Model A", label_b="Model B"):
    """
    Paired comparison (Section 4 of bootstrap_significance_log.docx) - the
    statistically correct way to ask "does B genuinely beat A", because it
    evaluates both models on the SAME resampled events each iteration,
    cancelling out event-specific noise that would otherwise show up as
    overlapping individual CIs even when the difference is real (exactly
    what happened with Dynamic K vs Fixed K=6).

    per_event_results_a and per_event_results_b MUST cover the same set of
    events (same keys) - they're different models scored on the identical
    test set, just with different predictions.
    """
    keys_a = set(per_event_results_a.keys())
    keys_b = set(per_event_results_b.keys())
    if keys_a != keys_b:
        missing_from_b = keys_a - keys_b
        missing_from_a = keys_b - keys_a
        raise ValueError(
            f"Event keys don't match between the two models - can't pair them.\n"
            f"In A but not B: {list(missing_from_b)[:5]}...\n"
            f"In B but not A: {list(missing_from_a)[:5]}...\n"
            f"(Usually means one model dropped an event, e.g. a field-size-1 event, "
            f"or the (event_id, category) tuples were built inconsistently.)"
        )

    rng = np.random.RandomState(seed)
    event_keys = list(keys_a)
    n_events = len(event_keys)

    paired_diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        sample_idx = rng.randint(0, n_events, size=n_events)
        sample_keys = [event_keys[j] for j in sample_idx]

        loss_a = (sum(per_event_results_a[k]['loss_sum'] for k in sample_keys)
                  / sum(per_event_results_a[k]['count'] for k in sample_keys))
        loss_b = (sum(per_event_results_b[k]['loss_sum'] for k in sample_keys)
                  / sum(per_event_results_b[k]['count'] for k in sample_keys))
        paired_diffs[i] = loss_a - loss_b   # positive = B improves on A

    mean_improvement = paired_diffs.mean()
    ci_low, ci_high = np.percentile(paired_diffs, [2.5, 97.5])
    b_never_wins_frac = (paired_diffs <= 0).mean()

    print(f"\n=== Paired bootstrap: {label_b} vs {label_a} ===")
    print(f"Mean improvement ({label_a} loss - {label_b} loss): {mean_improvement:.5f}")
    print(f"95% CI: [{ci_low:.5f}, {ci_high:.5f}]")
    print(f"Fraction of resamples where {label_b} did NOT beat {label_a}: {b_never_wins_frac:.1%}")

    if ci_low > 0:
        print(f">>> SIGNIFICANT: 95% CI excludes zero - {label_b} genuinely beats {label_a}.")
    elif ci_high < 0:
        print(f">>> SIGNIFICANT (reversed): {label_a} genuinely beats {label_b}.")
    else:
        print(f">>> NOT significant: 95% CI includes zero.")

    return mean_improvement, ci_low, ci_high


# ---------------------------------------------------------------------------
# Self-test / sanity check - run this file directly (`python bootstrap_utils.py`)
# to confirm the functions behave sensibly before trusting them on real
# model output. Uses synthetic data shaped like real per-event results, not
# your actual dissertation numbers - this is just checking the MATHS is
# right, not reproducing your results.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running self-test with synthetic data (98 fake events, like your test set)...\n")

    rng = np.random.RandomState(0)
    n_events = 98

    # Model A: fake per-event loss centred around 0.55, some event-to-event spread
    model_a = {}
    # Model B: genuinely better (centred around 0.46) with a SHARED noise term per
    # event, so the paired comparison should come out cleanly significant even
    # though the individual CIs will overlap a bit - this is the exact effect
    # documented for Dynamic K vs Fixed K=6.
    model_b = {}
    for e in range(n_events):
        count = rng.randint(50, 3000)  # field-size-driven pair count, like real events
        event_noise = rng.normal(0, 0.05)  # shared "how hard was this event to predict"
        loss_a_mean = 0.55 + event_noise + rng.normal(0, 0.02)
        loss_b_mean = 0.46 + event_noise + rng.normal(0, 0.02)  # same event_noise -> paired signal
        model_a[(e, 'men')] = {'loss_sum': loss_a_mean * count, 'count': count}
        model_b[(e, 'men')] = {'loss_sum': loss_b_mean * count, 'count': count}

    print("--- Individual CIs ---")
    event_level_bootstrap_ci(model_a, label="Model A")
    event_level_bootstrap_ci(model_b, label="Model B")

    print("\n--- Paired comparison ---")
    paired_bootstrap_comparison(model_a, model_b, label_a="Model A", label_b="Model B")

    print("\nSelf-test complete. If Model B's CI excludes zero above and the point")
    print("estimates/CIs look like sane cross-entropy values (roughly 0.3-0.7 range),")
    print("the module is behaving correctly - swap in your real per-event dicts next.")