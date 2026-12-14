# run_grm_bootstrap.py
#
# Different from the other three: compares GRM against ITS OWN NULL
# BASELINE, not against Dynamic K - they're on different loss scales
# (7-category vs binary cross-entropy), so this is the only valid
# comparison for GRM.

import pickle
from bootstrap_utils import event_level_bootstrap_ci, paired_bootstrap_comparison

with open('grm_test_per_event.pkl', 'rb') as f:
    grm_test_per_event = pickle.load(f)
with open('grm_null_per_event.pkl', 'rb') as f:
    grm_null_per_event = pickle.load(f)

print(f"Loaded GRM: {len(grm_test_per_event)} test events")
print(f"Loaded GRM null baseline: {len(grm_null_per_event)} test events\n")

print("--- Individual model confidence intervals (test set) ---")
event_level_bootstrap_ci(grm_null_per_event, label="GRM null baseline")
event_level_bootstrap_ci(grm_test_per_event, label="GRM")

print()
# label_a = null baseline, label_b = GRM - asks "does GRM improve on null?"
paired_bootstrap_comparison(grm_null_per_event, grm_test_per_event,
                             label_a="GRM null baseline", label_b="GRM")