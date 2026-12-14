# Replication code for "Beyond Male Backlash: Gender Attitudes and Partisan
# Evaluations among Young South Koreans, 2020–2026"
#
#   python analysis.py
#
# Reads the four survey files in data/ and writes every table and figure to
# results/python/. Output files are named after the table or figure they reproduce.

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'python'
YEARS = [2020, 2022, 2025, 2026]
AGE_GROUPS = ['20-29', '30-39', '40-49', '50-59', '60+']
REGIONS = ['Seoul', 'Yeongnam', 'Honam', 'Other']
PARTIES = ['Independent', 'Democratic', 'Conservative', 'Other']
EMPLOYMENT = ['Regular', 'Non-regular', 'Self-employed or family', 'Unemployed', 'Student', 'Other not employed']

# Controls in the models of party warmth
DEMOGRAPHIC = 'age + region + education + income'
ATTITUDINAL = DEMOGRAPHIC + ' + econ_past + econ_future + north + immigration_economy + immigration_society + redistribution'
FULL = ATTITUDINAL + ' + party + ideology'
SPECS = {'Demographic': DEMOGRAPHIC, 'Attitudinal': ATTITUDINAL, 'Full': FULL}
SLOPES = {'Women': ['hostility_c'], 'Men': ['hostility_c', 'male:hostility_c'], 'Men minus women': ['male:hostility_c']}

# Estimators of the gender gaps: covariates, weight
COMPOSITION = ' + age + I(age**2) + region + education + income + employment'
ESTIMATORS = {'Unadjusted': ('', None), 'Adjusted': (COMPOSITION, None), 'Weighted': ('', 'weight')}
MDE = stats.norm.ppf(.975) + stats.norm.ppf(.80)   # minimum detectable effect, 80% power


def load():
    d = pd.concat([pd.read_csv(HERE / 'data' / f'{y}_identity_data.csv').assign(year=y) for y in YEARS], ignore_index=True)
    d['region'] = pd.Categorical(d.region, REGIONS)
    d['party'] = pd.Categorical(d.party, PARTIES)
    d['employment'] = pd.Categorical(d.employment, EMPLOYMENT)
    d['sex'] = np.where(d.male == 1, 'Men', 'Women')
    d['cell'] = d.year.astype(str) + ' ' + d.sex
    d['young'] = d.age.between(20, 39).astype(int)
    d['age_group'] = pd.cut(d.age, [19, 29, 39, 49, 59, 110], labels=AGE_GROUPS)
    d['hostility'] = d[['hostile1', 'hostile2', 'hostile3']].mean(axis=1)
    d['hostility_c'] = d.hostility - 3
    d['redistribution'] = d[['redistribution1', 'redistribution2', 'redistribution3']].mean(axis=1)
    d['extremity'] = (d.ideology - 5).abs()
    d['higher_right'] = d[['conservative', 'reform']].max(axis=1, skipna=False)
    d['independent'] = (d.party == 'Independent').astype(int)
    d['university'] = (d.education >= 5).astype(int)
    d['education_band'] = pd.cut(d.education, [0, 3, 4, 6], labels=['High school or less', 'Two-year college', 'University or more'])
    return d


def fit(formula, data, weight=None):
    """OLS (or WLS) with HC3 standard errors."""
    if weight is None:
        m = smf.ols(formula, data).fit(cov_type='HC3')
    else:
        m = smf.wls(formula, data, weights=data[weight]).fit(cov_type='HC3')
    assert np.linalg.matrix_rank(m.model.exog) == m.model.exog.shape[1], formula
    return m


def contrast(m, vector):
    t = m.t_test(np.asarray(vector, float))
    low, high = np.asarray(t.conf_int()).ravel()
    return {'estimate': t.effect.item(), 'se': t.sd.item(), 'p': t.pvalue.item(), 'low': low, 'high': high}


def pick(m, terms):
    return np.isin(m.params.index, terms).astype(float)


def mean_ci(x):
    x = x.dropna()
    half = stats.t.ppf(.975, len(x) - 1) * x.sem()
    return {'n': len(x), 'mean': x.mean(), 'sd': x.std(), 'se': x.sem(), 'low': x.mean() - half, 'high': x.mean() + half}


def alpha(items):
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


# Raking weights: each gender is raked, wave by wave, to its own pooled distribution
def rake(z, targets, tol=1e-10):
    w = np.ones(len(z))
    for _ in range(1000):
        before = w.copy()
        for v, target in targets.items():
            key = z[v].astype(str).to_numpy()
            share = pd.Series(w).groupby(key).sum() / w.sum()
            w = w * np.array([target[k] / share[k] for k in key])
        if np.abs(w - before).max() < tol:
            break
    return w / w.mean()


def raking_weights(young, margins=('age_group', 'region', 'education_band', 'employment'), cap=5):
    w = pd.Series(np.nan, index=young.index)
    for _, zs in young.groupby('sex'):
        targets = {v: zs[v].astype(str).value_counts(normalize=True).to_dict() for v in margins}
        for _, z in zs.groupby('year'):
            wy = np.minimum(rake(z, targets), cap)
            w[z.index] = wy / wy.mean()
    return w


# Table 2 and Measures section: samples and reliability of the hostility index
def samples(d):
    items = ['hostile1', 'hostile2', 'hostile3']
    rows = []
    for y, z in d.groupby('year'):
        young = z[z.young == 1]
        rows.append({'year': y, 'n': len(z), 'age_min': z.age.min(), 'age_max': z.age.max(), 'n_18_19': (z.age < 20).sum(),
                     'n_20_39': len(young), 'men_20_39': (young.male == 1).sum(), 'women_20_39': (young.male == 0).sum(),
                     'complete_cases_20_39': young.ideology.notna().sum(),
                     'alpha_all': alpha(z[items]), 'alpha_young_men': alpha(young.loc[young.male == 1, items]),
                     'alpha_young_women': alpha(young.loc[young.male == 0, items])})
    return pd.DataFrame(rows)


# Table S3: means and sample composition, adults aged 20–39
def means(data, by, variables):
    rows = [{**dict(zip(by, key)), 'variable': v, **mean_ci(z[v])}
            for key, z in data.groupby(by, observed=True) for v in variables if z[v].notna().sum() > 1]
    return pd.DataFrame(rows)


def composition(young):
    rows = []
    for (y, sex), z in young.groupby(['year', 'sex']):
        r = {'year': y, 'sex': sex, 'n': len(z), 'mean_age': z.age.mean(), 'share_20s': (z.age <= 29).mean(),
             'mean_education': z.education.mean(), 'share_university': z.university.mean(), 'mean_income': z.income.mean()}
        for v in ['region', 'employment', 'party']:
            r.update({f'{v}_{k}': share for k, share in z[v].value_counts(normalize=True, sort=False).items()})
        rows.append(r)
    return pd.DataFrame(rows)


# Table S5: distribution of ideological self-placement
def ideology_distribution(young):
    labels = ['Strongly liberal (0-2)', 'Liberal (3-4)', 'Moderate (5)', 'Conservative (6-7)', 'Strongly conservative (8-10)']
    group = pd.cut(young.ideology, [-1, 2, 4, 5, 7, 10], labels=labels)
    counts = pd.crosstab([young.year, young.sex], group)
    out = counts.stack().rename('count').reset_index().rename(columns={'ideology': 'category'})
    out['percent'] = 100 * out['count'] / out.groupby(['year', 'sex'])['count'].transform('sum')
    return out


# Table 3, Figure 1, Tables S4 and S6: gender gaps and their changes
def gap_table(data, outcomes):
    rows = []
    for v in outcomes:
        z = data.dropna(subset=[v])
        years = sorted(z.year.unique())
        pairs = list(zip(years, years[1:])) + ([(years[0], years[-1])] if len(years) > 2 else [])
        for name, (covariates, weight) in ESTIMATORS.items():
            m = fit(f'{v} ~ 0 + cell{covariates}', z, weight)
            names = list(m.params.index)
            is_cell = np.array([n.startswith('cell[') for n in names])
            xbar = np.average(m.model.exog, axis=0, weights=None if weight is None else z[weight])

            def X(year, sex):   # wave-by-gender cell, covariates at their sample means
                x = np.where(is_cell, 0.0, xbar)
                x[names.index(f'cell[{year} {sex}]')] = 1
                return x

            def add(label, kind, vector):
                c = contrast(m, vector)
                rows.append({'outcome': v, 'estimator': name, 'contrast': label, 'kind': kind, 'n': int(m.nobs), **c, 'mde80': MDE * c['se']})

            for y in years:
                add(f'{y} women', 'level', X(y, 'Women'))
                add(f'{y} men', 'level', X(y, 'Men'))
                add(f'{y} gap', 'gap', X(y, 'Men') - X(y, 'Women'))
            for a, b in pairs:
                add(f'{b} minus {a} women', 'change', X(b, 'Women') - X(a, 'Women'))
                add(f'{b} minus {a} men', 'change', X(b, 'Men') - X(a, 'Men'))
                add(f'{b} minus {a} gap', 'gap change', X(b, 'Men') - X(b, 'Women') - X(a, 'Men') + X(a, 'Women'))
    return pd.DataFrame(rows)


# Table 4, Table S8: adults aged 20–39 compared with adults aged 40 and over
def age_contrasts(adult):
    rows = []
    for y in YEARS:
        for sex in ['Men', 'Women']:
            z = adult[(adult.year == y) & (adult.sex == sex)]
            for label, f in [('Unadjusted', 'hostility ~ young'), ('Region and education', 'hostility ~ young + region + education')]:
                m = fit(f, z)
                rows.append({'quantity': 'Hostility level', 'year': y, 'sex': sex, 'adjustment': label, 'n': int(m.nobs),
                             **contrast(m, pick(m, ['young']))})
            for spec in ['Demographic', 'Full']:
                m = fit(f'conservative ~ young * hostility_c + {SPECS[spec]}', z)
                rows.append({'quantity': 'Hostility slope', 'year': y, 'sex': sex, 'adjustment': spec, 'n': int(m.nobs),
                             **contrast(m, pick(m, ['young:hostility_c']))})
        m = fit('hostility ~ young * male', adult[adult.year == y])
        rows.append({'quantity': 'Hostility level', 'year': y, 'sex': 'Women minus men', 'adjustment': 'Unadjusted', 'n': int(m.nobs),
                     **contrast(m, -pick(m, ['young:male']))})
    return pd.DataFrame(rows)


# Table S7: coefficient estimates, full specification
def coefficients(complete):
    tables = []
    for y in YEARS:
        m = fit(f'conservative ~ male * hostility_c + {FULL}', complete[complete.year == y])
        ci = m.conf_int()
        tables.append(pd.DataFrame({'year': y, 'term': m.params.index, 'estimate': m.params.values, 'se': m.bse.values, 'p': m.pvalues.values,
                                    'low': ci[0].values, 'high': ci[1].values, 'n': int(m.nobs), 'r_squared': m.rsquared}))
    return pd.concat(tables, ignore_index=True)


# Figure 3, Table S8: hostility slopes within each gender
def slope_table(complete, analysis, dv='conservative', extra='', weight=None, years=YEARS):
    rows = []
    for y in years:
        z = complete[complete.year == y]
        for spec, controls in SPECS.items():
            m = fit(f'{dv} ~ male * hostility_c + {controls}{extra}', z, weight)
            for group, terms in SLOPES.items():
                rows.append({'analysis': analysis, 'outcome': dv, 'year': y, 'specification': spec, 'group': group, 'n': int(m.nobs),
                             **contrast(m, pick(m, terms))})
    return pd.DataFrame(rows)


# Joint test that the slopes of men and women are equal in every wave
def joint_tests(slopes):
    g = slopes[slopes.group == 'Men minus women'].assign(chi2=lambda s: (s.estimate / s.se) ** 2)
    t = g.groupby(['analysis', 'outcome', 'specification'], sort=False).chi2.agg(['sum', 'size']).reset_index()
    t = t.rename(columns={'sum': 'chi2', 'size': 'df'})
    t['p'] = stats.chi2.sf(t.chi2, t.df)
    return t


# Linkage section: share of the warmth gap linked to men's higher hostility, and the spread of hostility
def hostility_component(complete):
    rows, spread = [], []
    for y in YEARS:
        z = complete[complete.year == y]
        men, women = z[z.male == 1], z[z.male == 0]
        hostility_gap = men.hostility.mean() - women.hostility.mean()
        warmth_gap = men.conservative.mean() - women.conservative.mean()
        for spec in ['Demographic', 'Full']:
            m = fit(f'conservative ~ male * hostility_c + {SPECS[spec]}', z)
            c = contrast(m, pick(m, SLOPES['Men']) * hostility_gap)
            rows.append({'year': y, 'specification': spec, 'hostility_gap': hostility_gap, 'warmth_gap': warmth_gap, 'n': int(m.nobs),
                         **c, 'share_of_warmth_gap': c['estimate'] / warmth_gap})
        for sex, g in [('Men', men), ('Women', women)]:
            spread.append({'year': y, 'sex': sex, 'n': len(g), 'mean': g.hostility.mean(), 'sd': g.hostility.std(),
                           'share_at_maximum': (g.hostility == 5).mean()})
    return pd.DataFrame(rows), pd.DataFrame(spread)


# Table S9: slopes by party attachment and by education, waves pooled
def party_slopes(young):
    controls = 'C(year) + age + region + education + income + employment'
    rows = []
    for sex in ['Women', 'Men']:
        z = young[young.sex == sex]
        partisans = z[z.independent == 0].assign(party=lambda g: g.party.cat.remove_unused_categories())
        for group, data, f in [('Nonpartisans', z[z.independent == 1], f'conservative ~ hostility + {controls}'),
                               ('Partisans', partisans, f'conservative ~ hostility + party + {controls}'),
                               ('All', z, f'conservative ~ hostility + party + {controls}')]:
            m = fit(f, data)
            rows.append({'sex': sex, 'group': group, 'n': int(m.nobs), **contrast(m, pick(m, ['hostility']))})
        m = fit(f'conservative ~ hostility_c + hostility_c:independent + party + {controls}', z)
        rows.append({'sex': sex, 'group': 'Nonpartisans minus partisans', 'n': int(m.nobs), **contrast(m, pick(m, ['hostility_c:independent']))})
        m = fit(f'conservative ~ hostility_c * university + {controls.replace(" + education", "")}', z)
        for group, terms in [('Without university education', ['hostility_c']),
                             ('With university education', ['hostility_c', 'hostility_c:university']),
                             ('University minus non-university', ['hostility_c:university'])]:
            rows.append({'sex': sex, 'group': group, 'n': int(m.nobs), **contrast(m, pick(m, terms))})
    return pd.DataFrame(rows)


# Checks cited in the text: respondents aged 18–19 included; separate models by gender
def checks(d, complete):
    rows = []
    for y in YEARS:
        m = fit(f'conservative ~ male + hostility + {FULL}', d[(d.year == y) & d.age.between(18, 39)])
        rows.append({'year': y, 'check': 'Ages 18-39, full specification', 'n': int(m.nobs), **contrast(m, pick(m, ['hostility']))})
        for sex in ['Men', 'Women']:
            m = fit(f'conservative ~ hostility + {FULL}', complete[(complete.year == y) & (complete.sex == sex)])
            rows.append({'year': y, 'check': f'{sex} only, full specification', 'n': int(m.nobs), **contrast(m, pick(m, ['hostility']))})
    return pd.DataFrame(rows)


# Figures
def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=600, bbox_inches='tight')
    plt.close(fig)


def figure1(gaps):
    styles = {'Unadjusted': dict(fmt='o', color='.07', label='Unadjusted'),
              'Adjusted': dict(fmt='s', color='.33', label='Composition-adjusted'),
              'Weighted': dict(fmt='^', color='.6', mfc='white', label='Raking-weighted')}
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.5), sharey=True, layout='constrained')
    for ax, v, title in zip(axes, ['ideology', 'conservative'], ['Ideological self-placement', 'Conservative-party warmth']):
        for j, (name, style) in enumerate(styles.items()):
            g = gaps[(gaps.outcome == v) & (gaps.estimator == name) & (gaps.kind == 'gap')]
            ax.errorbar(np.arange(4) + (j - 1) * .17, g.estimate, yerr=[g.estimate - g.low, g.high - g.estimate],
                        linestyle='none', markersize=4.5, capsize=2, **style)
        ax.axhline(0, color='.5', linewidth=.7, linestyle='--')
        ax.set_xticks(range(4), YEARS)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.16)
    axes[0].set_ylabel('Gender gap, men minus women (0–10 scale)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='outside lower center', frameon=False)
    save(fig, 'figure1')


def figure2(by_age):
    styles = [dict(marker='o', linestyle='-', color='0'), dict(marker='s', linestyle='--', color='.2'),
              dict(marker='^', linestyle=':', color='.4', mfc='white'), dict(marker='D', linestyle='-.', color='.55', mfc='white'),
              dict(marker='x', linestyle=':', color='.65')]
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.6), sharey=True, layout='constrained')
    for ax, sex in zip(axes, ['Men', 'Women']):
        for age, style in zip(AGE_GROUPS, styles):
            g = by_age[(by_age.variable == 'hostility') & (by_age.sex == sex) & (by_age.age_group == age)]
            ax.plot(range(4), g['mean'], markersize=4, linewidth=1.2, label=age.replace('-', '–'), **style)
        ax.axhline(3, color='.5', linewidth=.7, linestyle='--')
        ax.set_xticks(range(4), YEARS)
        ax.set_ylim(2.25, 3.75)
        ax.set_yticks(np.arange(2.4, 3.7, .2))
        ax.set_title(sex)
        ax.grid(axis='y', alpha=.16)
    axes[0].set_ylabel('Mean hostility toward women (1–5)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=5, loc='outside lower center', frameon=False, title='Age group')
    save(fig, 'figure2')


def figure3(slopes):
    panels = [('Main', 'Demographic', 'Conservative party\ndemographic controls'), ('Main', 'Full', 'Conservative party\nfull controls'),
              ('Higher right-party rating', 'Full', 'Higher of People Power and\nReform Party, full controls')]
    styles = {'Women': dict(fmt='s', color='.5', mfc='white'), 'Men': dict(fmt='o', color='.07')}
    fig, axes = plt.subplots(1, 3, figsize=(4.6, 2.6), sharex=True, sharey=True, layout='constrained')
    for ax, (analysis, spec, title) in zip(axes, panels):
        for j, (group, style) in enumerate(styles.items()):
            g = slopes[(slopes.analysis == analysis) & (slopes.specification == spec) & (slopes.group == group)]
            ax.errorbar(g.estimate, g.year.map(YEARS.index) + (j - .5) * .24, xerr=[g.estimate - g.low, g.high - g.estimate],
                        linestyle='none', markersize=4.5, capsize=2, label=group, **style)
        ax.axvline(0, color='.5', linewidth=.7, linestyle='--')
        ax.set_title(title, fontsize=7)
        ax.grid(axis='x', alpha=.16)
    axes[0].set_yticks(range(4), YEARS)
    axes[0].set_ylim(3.6, -.6)
    axes[0].set_xlim(-1.1, 1.7)
    axes[0].set_xticks([-1, 0, 1])
    fig.supxlabel('Change in party warmth per one-point increase in hostility', fontsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='outside upper center', frameon=False)
    save(fig, 'figure3')


def figureS1(by_age):
    styles = {'Men': dict(color='.12', marker='o', linestyle='-'), 'Women': dict(color='.47', marker='s', linestyle='--')}
    fig, axes = plt.subplots(2, 2, figsize=(4.5, 4.5), layout='constrained')
    for i, (v, party) in enumerate([('democratic', 'Democratic Party'), ('conservative', 'Conservative party')]):
        for j, age in enumerate(AGE_GROUPS[:2]):
            ax = axes[i, j]
            for sex, style in styles.items():
                g = by_age[(by_age.variable == v) & (by_age.age_group == age) & (by_age.sex == sex)]
                ax.errorbar(np.arange(4) + (-.045 if sex == 'Men' else .045), g['mean'], yerr=[g['mean'] - g.low, g.high - g['mean']],
                            capsize=2, linewidth=1, markersize=3, label=sex, **style)
            ax.set_xticks(range(4), YEARS)
            ax.set_ylim(0, 7)
            ax.set_yticks([0, 2, 4, 6])
            ax.set_title(f'{party}\nAge {age}'.replace('-', '–'))
            ax.grid(axis='y', alpha=.16)
    fig.supylabel('Mean party feeling thermometer (0–10)', fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc='outside lower center', frameon=False)
    save(fig, 'figureS1')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.edgecolor': '.3',
                         'axes.spines.top': False, 'axes.spines.right': False})
    d = load()
    adult = d[d.age >= 20]
    young = adult[adult.young == 1].copy()
    young['weight'] = raking_weights(young)
    complete = young[young.ideology.notna()]   # ideology is the only variable with missing values
    recent = young[young.year >= 2025]

    slopes = pd.concat([slope_table(complete, 'Main'),
                        slope_table(complete, 'Employment controlled', extra=' + employment'),
                        slope_table(complete, 'Raking weighted', weight='weight'),
                        slope_table(complete, 'Reform Party warmth', dv='reform', years=[2025, 2026]),
                        slope_table(complete, 'Higher right-party rating', dv='higher_right', years=[2025, 2026])])
    component, spread = hostility_component(complete)
    by_age = means(adult, ['year', 'age_group', 'sex'], ['hostility', 'democratic', 'conservative'])
    tables = {
        'table2_samples': samples(d),
        'table3_gaps': gap_table(young, ['ideology', 'conservative', 'democratic', 'hostility']),
        'table4_age_contrasts': age_contrasts(adult),
        'figure2_means_by_age': by_age,
        'tableS3_means': means(young, ['year', 'sex'], ['ideology', 'extremity', 'hostility', 'conservative', 'democratic', 'reform']),
        'tableS3_composition': composition(young),
        'tableS4_gaps_by_age': pd.concat([gap_table(young[young.age_group == a], ['ideology', 'conservative', 'hostility']).assign(age_group=a)
                                          for a in AGE_GROUPS[:2]]),
        'tableS5_ideology_distribution': ideology_distribution(young),
        'tableS6_right_party_gaps': gap_table(recent, ['conservative', 'reform', 'higher_right']),
        'tableS7_coefficients': coefficients(complete),
        'tableS8_slopes': slopes,
        'tableS8_joint_tests': joint_tests(slopes),
        'tableS9_party_slopes': party_slopes(young),
        'text_hostility_component': component,
        'text_hostility_spread': spread,
        'text_checks': checks(d, complete),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f'{name}.csv', index=False)
    figure1(tables['table3_gaps'])
    figure2(by_age)
    figure3(slopes)
    figureS1(by_age)
    print('Done:', OUT)


if __name__ == '__main__':
    main()
