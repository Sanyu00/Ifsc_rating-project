# Predicting IFSC Bouldering Results with Rating Systems

This is the code for my MSc dissertation in Statistics and Data Science at the University of Bath (2026).

In competition bouldering, climbers never go head to head. Each one attempts the same set of problems in turn, and the score records tops, zones and attempts, not just a win or a loss. I wanted to know whether that richer score helps predict results, compared with rating models that only look at final placement.

To find out, I built and compared six models from four families. All of them were evaluated with the same pipeline on elite (senior) men's and women's qualification rounds from 2007 to 2024.

## Main findings

- **Elo with a dynamic K-factor did best**, with a test cross-entropy loss of 0.4595. It beat every other model, and an event-level paired bootstrap showed that every gap was significant.
- **Tuning mattered more than complexity.** Moving Elo's K-factor from the usual 32 to a tuned value of 6 cut test loss by about 15% (0.5481 to 0.4671). No richer model came close to that gain.
- **The metric changes the winner.** Plackett–Luce looked competitive on simple accuracy but was clearly worse on cross-entropy. I traced this to its ratings being squashed together.
- **Richer score data didn't help here.** The IRT models use tops, zones and attempts, but they still did worse than placement-based Elo. The dissertation explains why.

## Results

Test-set cross-entropy loss (2021–2024). Lower is better.

| Model | Validation loss | Test loss |
|---|---|---|
| Elo, dynamic K | 0.4303 | **0.4595** |
| Elo, fixed K = 6 (tuned) | 0.4346 | 0.4671 |
| Plackett–Luce | 0.4635 | 0.5195 |
| Elo, fixed K = 32 (untuned) | 0.5418 | 0.5481 |
| Glicko-2 | ~0.554 | 0.5730 |
| Rasch IRT (binary) | 0.5377 | 0.5924 |

The Graded Response Model predicts a different outcome, so its loss sits on a different scale and isn't in this table. I compared it against its own null baseline instead. It did worse than that baseline (1.8729 vs 1.7539 on test).

Dynamic K against each other model, using a paired event-level bootstrap (2,000 resamples):

| Comparison | Dynamic K wins by | 95% CI |
|---|---|---|
| vs fixed K = 6 | 0.0076 | [0.0049, 0.0103] |
| vs Plackett–Luce | 0.0600 | [0.0465, 0.0735] |
| vs Glicko-2 | 0.1130 | [0.1016, 0.1231] |
| vs Rasch IRT | 0.1327 | [0.1084, 0.1566] |

![Paired bootstrap: dynamic K vs fixed K = 6](plots/paired_bootstrap.png)

## How I evaluated the models

- **Split by season.** Train on 2007–2017, validate on 2018–2019, test on 2021–2024. I left out 2020 because COVID disrupted that season and it has only 76 elite entries.
- **The test set was used once.** I tuned everything on validation, refitted on train + validation, and then scored on test a single time.
- **Cross-entropy was the main metric.** It rewards well-judged confidence, not just picking the right winner. I also checked calibration with expected calibration error (ECE).
- **I bootstrapped by event, not by pair.** Pairs from the same event aren't independent, so resampling whole events gives honest confidence intervals.
- **Events are grouped by `(event_id, category)`.** Men's and women's fields share event IDs, so grouping by `event_id` alone would mix them.

## Data

The data is the public IFSC results dataset by mxmlnv on Kaggle (2024). After filtering to elite qualification rounds with a valid score, I had 19,710 entries from 3,208 athletes across 179 events.

Score strings come in two formats, and the parser handles both:

- 2007–2017: `5t7 8b8` (5 tops in 7 attempts, 8 bonus holds in 8 attempts)
- 2018–2024: `5T6z 15 13` (tops, zones, attempts to top, attempts to zone)

The data isn't included in this repo. Download it from Kaggle and put `entries.csv`, `events.csv` and `athletes.csv` in a `data/` folder.

## Repository layout

```
src/
  load_data.py            Parses scores, filters to elite qualification rounds, makes EDA plots
  parse_boulder.py        Regex parser for the two score formats
  elo_baseline.py         Elo with fixed K, plus early dynamic-K experiments
  plackett_luce.py        Plackett–Luce fitted by gradient ascent
  irt_model_starter.py    Early Rasch IRT exploration
  evaluation.py           Season split, cross-entropy, calibration (ECE), dynamic-K tuning,
                          Glicko-2, IRT, the GRM attempts pilot and segment analysis
  bootstrap_utils.py      Event-level and paired bootstrap functions
  run_*_bootstrap.py      Paired bootstrap tests against dynamic-K Elo
  plotting_style.py       Shared plot style
plots/                    Figures used in the dissertation
```

## Running it

I used Python 3.13. Run every script from the repo root, because the paths are relative to it.

```bash
pip install pandas numpy scipy matplotlib
python src/load_data.py        # builds data/boulder_elite.csv
python src/elo_baseline.py
python src/plackett_luce.py
python src/evaluation.py
```

The `run_*_bootstrap.py` scripts read per-event results saved as `.pkl` files. Those files are not in the repo.

## Author

Sanyukth Muthu, MSc Statistics and Data Science, University of Bath. Supervised by Luca Zanetti.
