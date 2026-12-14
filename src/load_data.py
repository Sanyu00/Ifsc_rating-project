import pandas as pd
import re
import os
import matplotlib.pyplot as plt

# just loading in the three csv files to start with, gonna check they all read in fine
entries = pd.read_csv('data/entries.csv')
events = pd.read_csv('data/events.csv')
athletes = pd.read_csv('data/athletes.csv')

# quick sanity check - make sure the shapes look right and nothing's obviously broken
print(entries.shape, events.shape, athletes.shape)
print(entries.head())

# how many rows per discipline - just want to see boulder/lead/speed/combined split
print(entries['discipline'].value_counts())

# only care about boulder for now, so filtering everything else out
boulder = entries[entries['discipline'] == 'boulder'].copy()
print(boulder.shape)

# taking a look at the raw score strings before I do anything to them
print(boulder[['qualification_score', 'semi_final_score', 'final_score']].head(10))

# checking how much is missing - makes sense semi/final will have way more blanks
# since not everyone makes it past qualification
print(boulder.isnull().sum())

# the score strings aren't all the same format across years, so checking that here
# before I try to write anything that parses them
sample_scores = boulder['qualification_score'].dropna().astype(str)

tz_pattern = re.compile(r'^\d+T\d+z\s+\d+\s+\d+$')   # newer format e.g. "5T6z 15 13"
tb_pattern = re.compile(r'^\d+t\d*\s+\d+b\d*$')       # older format e.g. "5t7 8b8"

tz_match = sample_scores.str.match(tz_pattern)
tb_match = sample_scores.str.match(tb_pattern)

print("TZ format (e.g. '5T6z 15 13'):", tz_match.sum())
print("tb format (e.g. '5t7 8b8'):", tb_match.sum())
print("Neither format:", (~tz_match & ~tb_match).sum())
print()
print("Examples of 'neither':")
print(sample_scores[~tz_match & ~tb_match].unique()[:15])
# turns out there's DNS/DQB (didn't start / disqualified) plus a few weird
# pure-number scores from some one-off event, gonna treat those as missing


def parse_score(v):
    # this function takes one score string and breaks it into actual numbers
    # e.g. "5T6z 15 13" -> tops=5, zones=6, top_attempts=15, zone_attempts=13
    # handles both the old and new format since they're written differently

    if pd.isna(v):
        return pd.Series([None, None, None, None], index=['tops', 'zones', 'top_attempts', 'zone_attempts'])

    v = str(v).strip()

    if v in ('DNS', 'DQB', 'DQ'):
        return pd.Series([None, None, None, None], index=['tops', 'zones', 'top_attempts', 'zone_attempts'])

    # try the new format first (2018 onwards)
    m = re.match(r'^(\d+)T(\d+)z\s+(\d+)\s+(\d+)$', v)
    if m:
        tops, zones, top_att, zone_att = map(int, m.groups())
        return pd.Series([tops, zones, top_att, zone_att], index=['tops', 'zones', 'top_attempts', 'zone_attempts'])

    # try the old format (2007-2017) - attempts are written right after each letter
    m = re.match(r'^(\d+)t(\d*)\s+(\d+)b(\d*)$', v)
    if m:
        tops = int(m.group(1))
        top_att = int(m.group(2)) if m.group(2) else 0
        zones = int(m.group(3))
        zone_att = int(m.group(4)) if m.group(4) else 0
        return pd.Series([tops, zones, top_att, zone_att], index=['tops', 'zones', 'top_attempts', 'zone_attempts'])

    # didn't match either format, giving up and returning blanks
    return pd.Series([None, None, None, None], index=['tops', 'zones', 'top_attempts', 'zone_attempts'])


# running the parser on all three rounds - qualification, semi final, final
# doing it in a loop so I'm not copy pasting the same thing three times
for col, prefix in [('qualification_score', 'qual'), ('semi_final_score', 'semi'), ('final_score', 'final')]:
    parsed = boulder[col].apply(parse_score)
    parsed.columns = [f'{prefix}_{c}' for c in parsed.columns]  # rename so qual/semi/final cols don't clash
    boulder = pd.concat([boulder, parsed], axis=1)

# checking the final round parsed properly - dropna so I only see people who actually made the final
print(boulder[['final_score', 'final_tops', 'final_zones', 'final_top_attempts', 'final_zone_attempts']].dropna().head(10))
print()
print(boulder.columns.tolist())

# now bringing in season/location from events, and gender/country from athletes
# so I've got everything in one table instead of having to join every time
events['season'] = pd.to_datetime(events['start_date']).dt.year
boulder = boulder.merge(events[['event_id', 'season', 'name', 'location']], on='event_id', how='left')
boulder = boulder.merge(athletes[['athlete_id', 'gender', 'country']], on='athlete_id', how='left')

print(boulder[['event_id', 'season', 'location', 'athlete_id', 'gender', 'country']].head())
print()
print("Season range:", boulder['season'].min(), "-", boulder['season'].max())

# saving this cleaned up version so I don't have to re-run all the parsing every single time
boulder.to_csv('data/boulder_parsed.csv', index=False)
print("Saved to data/boulder_parsed.csv")

# checking how much of the data actually has a usable qualification score
# (pre-2007 has none at all, that's the main thing dropping the count here)
usable = boulder[boulder['qual_tops'].notna()].copy()

print(f"Total boulder entries: {len(boulder):,}")
print(f"Entries with usable qualification score: {len(usable):,}")
print()
print("Entries per season (usable only):")
print(usable.groupby('season').size())
print()
print("Entries by category:")
print(usable['category'].value_counts())

# decided to just focus on elite men + women for now - keeps things consistent
# since youth/juniors run on a different circuit and age up into different categories
# can always come back and add them later as an extension if there's time
elite = usable[usable['category'].isin(['men', 'women'])].copy()

print(f"Elite entries (men + women): {len(elite):,}")
print()

# re-checking season coverage now that it's just elite - want to make sure
# there's still a decent number of entries per season and no big gaps
print("Elite entries per season:")
print(elite.groupby('season').size())
print()

# splitting that by gender too, just to see if men/women are roughly balanced
# or if one has way less data than the other
print("Elite entries per season by gender:")
print(elite.groupby(['season', 'gender']).size().unstack(fill_value=0))
print()

# how many unique athletes and events we're actually working with now
print(f"Unique athletes (elite): {elite['athlete_id'].nunique()}")
print(f"Unique events (elite): {elite['event_id'].nunique()}")

# saving this filtered version separately so I've always got the full boulder_parsed.csv
# as a backup, and this elite-only one for actually building the model on
elite.to_csv('data/boulder_elite.csv', index=False)
print("Saved to data/boulder_elite.csv")

# ---------------------------------------------------------------------------
# EDA: qualification round stats, top rate trend, attempts distribution
# ---------------------------------------------------------------------------

elite = pd.read_csv('data/boulder_elite.csv')

print("Qualification round stats:")
print(elite[['qual_tops', 'qual_zones', 'qual_top_attempts', 'qual_zone_attempts']].describe())
print()

elite['topped_at_least_one'] = elite['qual_tops'] > 0
print(f"Share of qual rounds with at least 1 top: {elite['topped_at_least_one'].mean():.1%}")
print()

print("Top rate by season:")
print(elite.groupby('season')['topped_at_least_one'].mean())
print()

print("Top rate by season and gender:")
print(elite.groupby(['season', 'gender'])['topped_at_least_one'].mean().unstack())
print()

topped_only = elite[elite['qual_tops'] > 0]
print("Attempts-to-top stats (only rows where at least 1 top happened):")
print(topped_only['qual_top_attempts'].describe())

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

os.makedirs('plots', exist_ok=True)

# plot 1: top rate by season, split by gender, with the 2018 rule change marked
fig, ax = plt.subplots(figsize=(9, 5))
top_by_season_gender = elite.groupby(['season', 'gender'])['topped_at_least_one'].mean().unstack()
top_by_season_gender.plot(ax=ax, marker='o')
ax.axvline(2018, color='red', linestyle='--', alpha=0.6, label='2018 scoring format change')
ax.set_title('Qualification top rate by season and gender')
ax.set_xlabel('Season')
ax.set_ylabel('Share of rounds with >=1 top')
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig('plots/top_rate_by_season.png', dpi=130)
plt.close()

# plot 2: distribution of tops and zones in qualification
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
elite['qual_tops'].value_counts().sort_index().plot(kind='bar', ax=axes[0], color='#4C72B0')
axes[0].set_title('Distribution of tops (qualification)')
axes[0].set_xlabel('Tops')
axes[0].set_ylabel('Count')

elite['qual_zones'].value_counts().sort_index().plot(kind='bar', ax=axes[1], color='#DD8452')
axes[1].set_title('Distribution of zones (qualification)')
axes[1].set_xlabel('Zones')
plt.tight_layout()
plt.savefig('plots/tops_zones_distribution.png', dpi=130)
plt.close()

# plot 3: attempts-to-top, only for people who actually topped
fig, ax = plt.subplots(figsize=(7, 4.5))
topped_only['qual_top_attempts'].plot(kind='hist', bins=25, ax=ax, color='#55A868')
ax.set_title('Attempts needed to top (when topped)')
ax.set_xlabel('Attempts')
plt.tight_layout()
plt.savefig('plots/attempts_to_top.png', dpi=130)
plt.close()

print("Saved 3 plots to the plots/ folder")

# plot 4: missingness by season (usable vs missing, by format)
boulder['qual_fmt'] = boulder['qualification_score'].apply(
    lambda v: 'missing' if pd.isna(v)
    else 'dns_dq' if str(v).strip() in ('DNS', 'DQB', 'DQ')
    else 'TZ' if re.match(r'^\d+T\d+z\s+\d+\s+\d+$', str(v))
    else 'tb' if re.match(r'^\d+t\d*\s+\d+b\d*$', str(v))
    else 'other'
)

fig, ax = plt.subplots(figsize=(11, 5))
season_fmt = boulder.groupby(['season', 'qual_fmt']).size().unstack(fill_value=0)
col_order = [c for c in ['TZ', 'tb', 'dns_dq', 'other', 'missing'] if c in season_fmt.columns]
season_fmt = season_fmt[col_order]
season_fmt.plot(kind='bar', stacked=True, ax=ax,
                 color={'TZ': '#4C72B0', 'tb': '#55A868', 'dns_dq': '#C44E52', 'other': '#8172B2', 'missing': '#DDDDDD'})
ax.set_title('Boulder qualification data: usable vs missing, by season')
ax.set_xlabel('Season')
ax.set_ylabel('Number of entries')
ax.legend(title='Status')
plt.tight_layout()
plt.savefig('plots/missingness_by_season.png', dpi=130)
plt.close()

# plot 5: qualification -> semi -> final funnel
funnel_counts = {
    'Qualification': boulder['qualification_score'].notna().sum(),
    'Semi-final': boulder['semi_final_score'].notna().sum(),
    'Final': boulder['final_score'].notna().sum(),
}
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(funnel_counts.keys(), funnel_counts.values(), color=['#4C72B0', '#DD8452', '#55A868'])
ax.set_title('Entries with a score, by round\n(fewer athletes reach later rounds - expected)')
ax.set_ylabel('Number of entries')
for i, v in enumerate(funnel_counts.values()):
    ax.text(i, v + 500, f'{v:,}', ha='center')
plt.tight_layout()
plt.savefig('plots/round_funnel.png', dpi=130)
plt.close()

print("Saved missingness_by_season.png and round_funnel.png to plots/")

# ---------------------------------------------------------------------------
# FIGURE 3.6: athlete career-appearances distribution
#
# Not previously plotted anywhere in load_data.py - the other five Data
# chapter figures all existed already, this is the one genuinely missing.
# Matches plotting_style.py conventions (same rcParams, same colour usage
# pattern, saved to plots/ the same way).
#
# Paste this at the end of load_data.py, after `elite` has been built
# (i.e. after the men/women filtering step).
# ---------------------------------------------------------------------------

from plotting_style import set_dissertation_style, COLORS, save_chart
import matplotlib.pyplot as plt

# how many qualification-round appearances does each athlete have, across
# the full 2007-2024 elite dataset?
appearances_per_athlete = elite.groupby('athlete_id').size()

print("Career appearances per athlete: summary")
print(appearances_per_athlete.describe())
print()
print(f"Median appearances: {appearances_per_athlete.median()}")
print(f"Athletes with exactly 1 appearance: {(appearances_per_athlete == 1).sum():,} "
      f"({(appearances_per_athlete == 1).mean():.1%} of athletes)")
print(f"Athletes with <= 3 appearances: {(appearances_per_athlete <= 3).sum():,} "
      f"({(appearances_per_athlete <= 3).mean():.1%} of athletes)")
print()

# two different "share" framings worth having both of, since data_draft.docx
# and the earlier working outline don't agree on which one was meant:
low_app_athletes_1 = appearances_per_athlete[appearances_per_athlete == 1]
low_app_athletes_3 = appearances_per_athlete[appearances_per_athlete <= 3]

entries_from_1app_athletes = low_app_athletes_1.sum()
entries_from_3app_athletes = low_app_athletes_3.sum()

print(f"Entries contributed by 1-appearance athletes: {entries_from_1app_athletes:,} "
      f"({entries_from_1app_athletes / len(elite):.1%} of all entries)")
print(f"Entries contributed by <=3-appearance athletes: {entries_from_3app_athletes:,} "
      f"({entries_from_3app_athletes / len(elite):.1%} of all entries)")

# ---------------------------------------------------------------------------
# The chart itself: bar chart of athlete count by total career appearances,
# bucketed at the tail so a handful of 40+ appearance veterans don't
# stretch the x-axis out to nothing. This avoids the ambiguity of picking
# one donut-chart split - it shows the whole distribution, and the two
# percentages above can be quoted in the text however you decide to frame it.
# ---------------------------------------------------------------------------

set_dissertation_style()

# bucket: 1, 2, 3, 4, 5, 6-10, 11-20, 21+
def bucket_appearances(n):
    if n <= 5:
        return str(n)
    elif n <= 10:
        return '6-10'
    elif n <= 20:
        return '11-20'
    else:
        return '21+'

bucketed = appearances_per_athlete.apply(bucket_appearances)
bucket_order = ['1', '2', '3', '4', '5', '6-10', '11-20', '21+']
bucket_counts = bucketed.value_counts().reindex(bucket_order, fill_value=0)

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.bar(bucket_counts.index, bucket_counts.values, color=COLORS['elo'])
ax.set_title('Distribution of elite athletes by total career\nqualification-round appearances (2007-2024)')
ax.set_xlabel('Total career appearances')
ax.set_ylabel('Number of athletes')
for i, v in enumerate(bucket_counts.values):
    ax.text(i, v + max(bucket_counts.values) * 0.01, f'{v:,}', ha='center', fontsize=9)
plt.tight_layout()
save_chart(fig, 'career_appearances_distribution.png')
