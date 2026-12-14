# run_pl_bootstrap.py
#
# Loads the per-event dicts saved by evaluation.py and runs the two
# bootstrap functions from bootstrap_utils.py against them. This is the
# actual "close the gap" step - everything before this was getting the
# right numbers into the right shape.

import pickle
from bootstrap_utils import event_level_bootstrap_ci, paired_bootstrap_comparison

# these .pkl files were saved by evaluation.py in whatever directory you
# ran it from - if this script errors with FileNotFoundError, check you're
# running it from that same directory (or adjust the path below)
with open('dynk_test_per_event.pkl', 'rb') as f:
    dynk_test_per_event = pickle.load(f)
with open('pl_test_per_event.pkl', 'rb') as f:
    pl_test_per_event = pickle.load(f)

print(f"Loaded Dynamic K: {len(dynk_test_per_event)} test events")
print(f"Loaded Plackett-Luce: {len(pl_test_per_event)} test events\n")

print("--- Individual model confidence intervals (test set) ---")
event_level_bootstrap_ci(dynk_test_per_event, label="Elo Dynamic K")
event_level_bootstrap_ci(pl_test_per_event, label="Plackett-Luce")

print()
paired_bootstrap_comparison(pl_test_per_event, dynk_test_per_event,
                             label_a="Plackett-Luce", label_b="Elo Dynamic K")