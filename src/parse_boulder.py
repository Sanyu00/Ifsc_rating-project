"""
Parse IFSC boulder round scores into numeric columns.

Two historical formats found in entries.csv:
  - 2007-2017 ("tb" format):  "5t7 8b8"     -> 5 tops (7 attempts), 8 bonus/zones (8 attempts)
  - 2018-2024 ("TZ" format):  "5T6z 15 13"  -> 5 tops, 6 zones, 15 attempts-to-top, 13 attempts-to-zone
  - 1998-2006: no round-level score recorded (missing) - only final placement available elsewhere
  - Non-standard: 'DNS', 'DQB' (did not start / disqualified), and a handful of pure-points
    scores from exhibition-style events (e.g. NEOM Masters 2024) which use a different format
    entirely and should be treated as out of scope for a T/Z model.
"""
import re
import pandas as pd

TZ_RE = re.compile(r'^(\d+)T(\d+)z\s+(\d+)\s+(\d+)$')
TB_RE = re.compile(r'^(\d+)t(\d*)\s+(\d+)b(\d*)$')
DNS_VALUES = {'DNS', 'DQB', 'DQ'}


def parse_score(v):
    """Return dict with tops, zones, top_attempts, zone_attempts, format."""
    if pd.isna(v):
        return dict(tops=None, zones=None, top_attempts=None, zone_attempts=None, fmt='missing')
    v = str(v).strip()
    if v in DNS_VALUES:
        return dict(tops=None, zones=None, top_attempts=None, zone_attempts=None, fmt='dns_dq')

    m = TZ_RE.match(v)
    if m:
        tops, zones, top_att, zone_att = map(int, m.groups())
        return dict(tops=tops, zones=zones, top_attempts=top_att, zone_attempts=zone_att, fmt='TZ')

    m = TB_RE.match(v)
    if m:
        tops = int(m.group(1))
        top_att = int(m.group(2)) if m.group(2) else 0
        zones = int(m.group(3))
        zone_att = int(m.group(4)) if m.group(4) else 0
        return dict(tops=tops, zones=zones, top_attempts=top_att, zone_attempts=zone_att, fmt='tb')

    return dict(tops=None, zones=None, top_attempts=None, zone_attempts=None, fmt='other')


def parse_column(df, col, prefix):
    parsed = df[col].apply(parse_score).apply(pd.Series)
    parsed.columns = [f'{prefix}_{c}' for c in parsed.columns]
    return parsed


def load_boulder():
    entries = pd.read_csv('data/entries.csv')
    events = pd.read_csv('data/events.csv')
    athletes = pd.read_csv('data/athletes.csv')

    events['season'] = pd.to_datetime(events['start_date']).dt.year
    b = entries[entries['discipline'] == 'boulder'].copy()
    b = b.merge(events[['event_id', 'season', 'name', 'location']], on='event_id', how='left')
    b = b.merge(athletes[['athlete_id', 'gender', 'country']], on='athlete_id', how='left')

    for col, prefix in [('qualification_score', 'qual'), ('semi_final_score', 'semi'), ('final_score', 'final')]:
        b = pd.concat([b, parse_column(b, col, prefix)], axis=1)

    return b


if __name__ == '__main__':
    b = load_boulder()
    print(f'Total boulder entries: {len(b):,}')
    print(f'Seasons covered: {int(b.season.min())}-{int(b.season.max())}')
    print()
    print('Qualification score format breakdown:')
    print(b['qual_fmt'].value_counts())
    b.to_csv('data/boulder_parsed.csv', index=False)
    print('\nSaved parsed data to data/boulder_parsed.csv')
