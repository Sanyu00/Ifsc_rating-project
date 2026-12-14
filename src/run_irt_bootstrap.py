# run_irt_bootstrap.py
#
# Same pattern as run_pl_bootstrap.py - loads the saved per-event dicts,
# runs individual CIs, then the paired comparison against Dynamic K.

import pickle
from bootstrap_utils import event_level_bootstrap_ci, paired_bootstrap_comparison

with open('dynk_test_per_event.pkl', 'rb') as f:
    dynk_test_per_event = pickle.load(f)
with open('irt_test_per_event.pkl', 'rb') as f:
    irt_test_per_event = pickle.load(f)

print(f"Loaded Dynamic K: {len(dynk_test_per_event)} test events")
print(f"Loaded Binary IRT: {len(irt_test_per_event)} test events\n")

print("--- Individual model confidence intervals (test set) ---")
event_level_bootstrap_ci(dynk_test_per_event, label="Elo Dynamic K")
event_level_bootstrap_ci(irt_test_per_event, label="Binary IRT")

print()
paired_bootstrap_comparison(irt_test_per_event, dynk_test_per_event,
                             label_a="Binary IRT", label_b="Elo Dynamic K")