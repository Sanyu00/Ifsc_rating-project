# shared plotting style for the dissertation - import this at the top of
# any script that makes a chart, so every figure in the write-up looks
# consistent rather than each one having its own random matplotlib defaults

import matplotlib.pyplot as plt
import matplotlib as mpl

# a small, consistent colour palette used across every chart - reusing
# the same colours for the same MEANING throughout the dissertation
# (e.g. blue always = Elo, orange always = Plackett-Luce, green always = IRT)
COLORS = {
    'elo': '#4C72B0',
    'plackett_luce': '#DD8452',
    'irt': '#55A868',
    'bad': '#C44E52',
    'neutral': '#8172B2',
    'reference_line': '#999999',
}


def set_dissertation_style():
    # call this once at the top of any plotting script - applies clean,
    # readable defaults suitable for print (docx/pdf), not just screen
    mpl.rcParams.update({
        'font.size': 11,
        'font.family': 'sans-serif',
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,
        'legend.frameon': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.dpi': 160,          # high-res, prints cleanly in a docx/pdf
        'savefig.bbox': 'tight',
    })


def save_chart(fig, filename, plots_dir='plots'):
    # every chart gets saved to the same plots/ folder with consistent
    # high resolution, so nothing needs re-generating at export time
    import os
    os.makedirs(plots_dir, exist_ok=True)
    fig.savefig(f'{plots_dir}/{filename}', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {plots_dir}/{filename}")


def bar_comparison_chart(labels, values, title, ylabel, filename,
                           colors=None, reference_line=None, reference_label=None,
                           value_format='{:.4f}'):
    # generic "compare N things as bars" chart - used for model comparisons,
    # K sweeps summarised as bars, etc. Handles the repetitive styling so
    # each individual script doesn't need to redo it
    set_dissertation_style()
    fig, ax = plt.subplots(figsize=(8, 5.5))

    bar_colors = colors if colors else [COLORS['elo']] * len(labels)
    bars = ax.bar(labels, values, color=bar_colors, width=0.55)

    if reference_line is not None:
        ax.axhline(reference_line, color=COLORS['reference_line'], linestyle='--',
                    alpha=0.7, label=reference_label)
        ax.legend()

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, v + max(values)*0.015,
                 value_format.format(v), ha='center', fontsize=10, fontweight='bold')

    save_chart(fig, filename)


def line_sweep_chart(x_values, y_values, title, xlabel, ylabel, filename,
                       highlight_x=None, highlight_label=None, color=None):
    # generic "sweep a parameter, show the curve" chart - used for the K
    # sweeps, learning rate sweeps, etc.
    set_dissertation_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(x_values, y_values, marker='o', color=color or COLORS['elo'], linewidth=2)

    if highlight_x is not None:
        ax.axvline(highlight_x, color=COLORS['bad'], linestyle='--', alpha=0.7,
                    label=highlight_label)
        ax.legend()

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save_chart(fig, filename)


def calibration_chart(calibration_rows, title, filename, color=None, label=None):
    # generic calibration/reliability diagram - takes the same list-of-dicts
    # format returned by calibration_table() in evaluation.py
    set_dissertation_style()
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot([0, 1], [0, 1], linestyle='--', color=COLORS['reference_line'],
             alpha=0.6, label='Perfect calibration')

    predicted = [row['avg_predicted'] for row in calibration_rows]
    actual = [row['actual_win_rate'] for row in calibration_rows]
    counts = [row['count'] for row in calibration_rows]
    sizes = [c / max(counts) * 400 + 60 for c in counts]

    ax.scatter(predicted, actual, s=sizes, color=color or COLORS['elo'],
               alpha=0.8, zorder=3, label=label or 'Model')

    for p, a, c in zip(predicted, actual, counts):
        ax.annotate(f'n={c:,}', (p, a), textcoords="offset points",
                     xytext=(8, -3), fontsize=8, color='gray')

    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('Actual outcome rate')
    ax.set_title(title)
    ax.legend(loc='upper left')
    save_chart(fig, filename)