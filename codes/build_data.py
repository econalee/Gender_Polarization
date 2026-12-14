# How the files in data/ were derived from the original survey files.
#
# The original files are not distributed, so this script is included as
# documentation of the recoding. With the original files it is run as
#
#   python build_data.py ORIGINAL_DIR data

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ITEMS = {
    2020: dict(file='정체성 관련 설문조사_data_20200814.xlsx', sheet='DATA', age='SQ2', ideology='Q3_1',
               hostile=['Q59_1', 'Q59_2', 'Q59_3'], democratic='Q6_1', conservative='Q6_3',
               party=['Q1', 'Q1_1', 'Q1_2'], other_party_max=6, income='Q37', econ_past='Q45_1', econ_future='Q46_1',
               north='Q67_6', immigration=['Q24_3', 'Q24_6'], redistribution=['Q67_3', 'Q67_4', 'Q67_5'], employment='DQ3'),
    2022: dict(file='D_최종_한국인 인식조사_0624_2022 data.xlsx', sheet='Sheet1', age='연령', ideology='Q2x1',
               hostile=['Q51x1', 'Q51x2', 'Q51x3'], democratic='Q5x1', conservative='Q5x3',
               party=['Q1', 'Q1_1', 'Q1_2'], other_party_max=4, income='Q33', econ_past='Q41x1', econ_future='Q42x1',
               north='Q52x6', immigration=['Q18x3', 'Q18x6'], redistribution=['Q52x3', 'Q52x4', 'Q52x5'], employment='DQ3'),
    2025: dict(file='정체성 설문조사_20250609092020.xlsx', sheet='DATA', age='SQ2_2', ideology='Q99_1',
               hostile=['Q95_1', 'Q95_2', 'Q95_3'], democratic='Q102_1', conservative='Q102_3', reform='Q102_5',
               party=['Q98', 'Q98_1', 'Q98_2'], other_party_max=4, income='Q71', econ_past='Q85_1', econ_future='Q86_1',
               north='Q43_6', immigration=['Q56_3', 'Q56_6'], redistribution=['Q43_3', 'Q43_4', 'Q43_5'], employment='DQ4'),
    2026: dict(file='DATA_2026년 한국인 인식조사_20260728.xlsx', sheet='DATA', age='SQ2OPEN_2', ideology='Q146_1',
               hostile=['Q142_1', 'Q142_2', 'Q142_3'], democratic='Q149_1', conservative='Q149_3', reform='Q149_5',
               party=['Q145', 'Q145_1', 'Q145_2'], other_party_max=5, income='Q115', econ_past='Q130_1', econ_future='Q131_1',
               north='Q75_6', immigration=['Q100_3', 'Q100_6'], redistribution=['Q75_3', 'Q75_4', 'Q75_5'], employment='DQ4'),
}
# Region codes: 17 provinces in 2020 and 2022, 8 regions in 2025 and 2026
REGION_17 = {1: 'Seoul', 5: 'Honam', 13: 'Honam', 14: 'Honam', 2: 'Yeongnam', 3: 'Yeongnam', 7: 'Yeongnam', 15: 'Yeongnam', 16: 'Yeongnam'}
REGION_8 = {1: 'Seoul', 7: 'Honam', 5: 'Yeongnam', 6: 'Yeongnam'}
EMPLOYMENT = {1: 'Regular', 2: 'Non-regular', 3: 'Self-employed or family', 4: 'Self-employed or family', 5: 'Unemployed',
              7: 'Student', 6: 'Other not employed', 8: 'Other not employed', 9: 'Other not employed', 10: 'Other not employed'}


def valid(s, low, high):
    z = pd.to_numeric(s, errors='coerce')
    return z.where(z.between(low, high) & (z == z.round()))


def build(year, src):
    s = ITEMS[year]
    raw = pd.read_excel(Path(src) / s['file'], sheet_name=s['sheet'])
    d = pd.DataFrame(index=raw.index)
    d['male'] = valid(raw.SQ1, 1, 2).map({1: 1, 2: 0})
    d['age'] = valid(raw[s['age']], 18, 110)
    r = valid(raw.SQ3, 1, 17 if year < 2025 else 8)
    d['region'] = r.map(REGION_17 if year < 2025 else REGION_8).where(r.notna()).fillna('Other').where(r.notna())
    d['education'] = valid(raw.DQ1, 1, 6)
    d['income'] = valid(raw[s['income']], 1, 11)
    d['employment'] = valid(raw[s['employment']], 1, 10).map(EMPLOYMENT)
    gate, lean, pid = [pd.to_numeric(raw[c], errors='coerce') for c in s['party']]
    identified = (gate == 1) | ((gate == 2) & (lean == 1))
    independent = (gate == 2) & (lean == 2)
    d['party'] = None
    d.loc[independent, 'party'] = 'Independent'
    d.loc[identified & (pid == 1), 'party'] = 'Democratic'
    d.loc[identified & (pid == 2), 'party'] = 'Conservative'
    d.loc[identified & pid.between(3, s['other_party_max']), 'party'] = 'Other'
    d['ideology'] = valid(raw[s['ideology']], 0, 10)          # 11 = don't know -> missing
    d['democratic'] = valid(raw[s['democratic']], 0, 10)
    d['conservative'] = valid(raw[s['conservative']], 0, 10)
    if 'reform' in s:
        d['reform'] = valid(raw[s['reform']], 0, 10)
    for j, c in enumerate(s['hostile'], 1):
        d[f'hostile{j}'] = 6 - valid(raw[c], 1, 5)
    d['econ_past'] = valid(raw[s['econ_past']], 1, 5)
    d['econ_future'] = valid(raw[s['econ_future']], 1, 5)
    d['north'] = 5 - valid(raw[s['north']], 1, 4)
    d['immigration_economy'] = 6 - valid(raw[s['immigration'][0]], 1, 5)
    d['immigration_society'] = 6 - valid(raw[s['immigration'][1]], 1, 5)
    for j, c in enumerate(s['redistribution'], 1):
        d[f'redistribution{j}'] = 5 - valid(raw[c], 1, 4)
    assert d.drop(columns='ideology').notna().all().all(), f'{year}: unexpected missing values'
    whole = [c for c in d.columns if c not in ('region', 'employment', 'party')]
    d[whole] = d[whole].astype('Int64')
    return d


if __name__ == '__main__':
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for year in ITEMS:
        d = build(year, src)
        d.to_csv(out / f'{year}_identity_data.csv', index=False)
        print(year, d.shape, 'ideology missing:', int(d.ideology.isna().sum()))
