# run_glicko_bootstrap.py
#
# Same pattern as run_pl_bootstrap.py / run_irt_bootstrap.py.

import pickle
from bootstrap_utils import event_level_bootstrap_ci, paired_bootstrap_comparison

with open('dynk_test_per_event.pkl', 'rb') as f:
    dynk_test_per_event = pickle.load(f)
with open('glicko_test_per_event.pkl', 'rb') as f:
    glicko_test_per_event = pickle.load(f)

print(f"Loaded Dynamic K: {len(dynk_test_per_event)} test events")
print(f"Loaded Glicko-2: {len(glicko_test_per_event)} test events\n")

print("--- Individual model confidence intervals (test set) ---")
event_level_bootstrap_ci(dynk_test_per_event, label="Elo Dynamic K")
event_level_bootstrap_ci(glicko_test_per_event, label="Glicko-2")

print()
paired_bootstrap_comparison(glicko_test_per_event, dynk_test_per_event,
                             label_a="Glicko-2", label_b="Elo Dynamic K")
                             