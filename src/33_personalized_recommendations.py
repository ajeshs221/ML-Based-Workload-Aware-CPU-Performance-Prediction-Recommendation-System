import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
CATEGORIES = ['Development', 'Rendering', 'Scientific', 'Media', 'Compression']
LABELS = dict(zip(CATEGORIES, ['Software Development', '3D Rendering',
    'Scientific Computing', 'Media Processing', 'Data Compression']))
NUMERIC = ['cores', 'threads', 'base_clock_ghz', 'boost_clock_ghz', 'reported_tdp_w']
REFERENCE_PROFILES = {name: dict(zip(CATEGORIES, values)) for name, values in [
    ('Software Developer', [50, 5, 25, 10, 10]),
    ('Data Scientist', [25, 5, 60, 5, 5]),
    ('3D Artist', [10, 65, 5, 15, 5]),
    ('Content Creator', [10, 40, 5, 40, 5]),
    ('Compression Intensive', [10, 5, 5, 10, 70]),
    ('Balanced User', [20, 20, 20, 20, 20]),
]}


def normalize_weights(weights):
    unknown = set(weights) - set(CATEGORIES)
    if unknown:
        raise ValueError(f'Unknown workloads: {unknown}')
    values = pd.Series({c: float(weights.get(c, 0)) for c in CATEGORIES})
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Weights must be finite and nonnegative.')
    if values.max() <= 0:
        raise ValueError('At least one workload weight must be positive.')
    values = values / values.max()
    return values / values.sum()


class PersonalizedEngine:
    def __init__(self, results=RESULTS, processed=PROCESSED):
        self.results = Path(results)
        self.processed = Path(processed)
        catalog = pd.read_csv(self.results / 'recommendation_cpu_catalog.csv')
        workloads = pd.read_csv(self.results / 'recommendation_workload_scores.csv')
        self.overall = pd.read_csv(self.results / 'recommendation_overall_scores.csv')
        validation = pd.read_csv(self.results / 'validation_ranking_metrics.csv')
        train = pd.read_csv(self.processed / 'cpu_train.csv')
        required = {'cpu_key', 'spec_name', 'manufacturer', 'model_split', 'boost_clock_status', *NUMERIC}
        if not required.issubset(catalog.columns):
            raise ValueError(f'Missing catalog columns: {required - set(catalog.columns)}')
        if catalog.empty or catalog['cpu_key'].isna().any() or catalog['cpu_key'].duplicated().any():
            raise ValueError('Invalid CPU catalog keys.')
        if not catalog['manufacturer'].isin(['AMD', 'Intel']).all():
            raise ValueError('Unexpected manufacturer in CPU catalog.')
        if workloads.duplicated(['cpu_key', 'category']).any():
            raise ValueError('Duplicate CPU-workload records.')
        if set(workloads['category']) != set(CATEGORIES):
            raise ValueError('Unexpected workload categories.')
        if len(workloads) != len(catalog) * len(CATEGORIES):
            raise ValueError('Incomplete workload grid.')
        if not np.isfinite(workloads['workload_score']).all() or (workloads['workload_score'] <= 0).any():
            raise ValueError('Invalid workload scores.')
        if not workloads['observed_coverage_percent'].between(0, 100).all():
            raise ValueError('Invalid historical coverage values.')
        self.scores = workloads.pivot(index='cpu_key', columns='category', values='workload_score').reindex(columns=CATEGORIES)
        self.coverage = workloads.pivot(index='cpu_key', columns='category', values='observed_coverage_percent').reindex(index=self.scores.index, columns=CATEGORIES)
        if self.scores.isna().any().any() or self.coverage.isna().any().any() or set(self.scores.index) != set(catalog['cpu_key']):
            raise ValueError('Score/coverage grid does not match CPU catalog.')
        self.training_ranges = pd.DataFrame([{
            'feature': f, 'training_min': train[f].min(),
            'training_max': train[f].max(), 'training_median': train[f].median(),
            'training_missing_records': int(train[f].isna().sum())
        } for f in NUMERIC])
        if not np.isfinite(self.training_ranges[['training_min', 'training_max', 'training_median']]).all().all():
            raise ValueError('Invalid training specification ranges.')
        audit = []
        for _, cpu in catalog.iterrows():
            missing, outside = [], []
            for _, r in self.training_ranges.iterrows():
                f = r['feature']
                value = cpu[f]
                if pd.isna(value):
                    missing.append(f)
                elif not np.isfinite(value):
                    raise ValueError(f'Invalid CPU specification: {cpu["cpu_key"]}, {f}')
                elif value < r['training_min'] or value > r['training_max']:
                    outside.append(f)
            audit.append({'cpu_key': cpu['cpu_key'],
                'missing_feature_count': len(missing), 'missing_features': ', '.join(missing),
                'outside_training_range_count': len(outside),
                'outside_training_range_features': ', '.join(outside),
                'specification_status': 'Outside training range' if outside else 'Missing specifications' if missing else 'Within individual training ranges'})
        self.specification_audit = pd.DataFrame(audit)
        self.catalog = catalog.merge(self.specification_audit, on='cpu_key', validate='one_to_one')
        self.validation = validation[validation['category'].isin(CATEGORIES)].copy()
        if self.validation['category'].duplicated().any() or set(self.validation['category']) != set(CATEGORIES):
            raise ValueError('Invalid workload validation table.')
        flags = self.validation['ranking_defined'].astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False})
        if flags.isna().any():
            raise ValueError('Invalid validation status flags.')
        self.validation['ranking_defined'] = flags
        self.validated = self.validation.set_index('category')['ranking_defined'].to_dict()
        self.mape = self.validation.set_index('category')['workload_MAPE_percent'].to_dict()
        self.check_consistency()

    def recommend(self, weights, manufacturer='Any', max_tdp=None, top_n=3,
                  profile_name='Custom', *, min_cores=None, min_threads=None,
                  min_base=None, min_boost=None, min_coverage=None,
                  require_known_boost=False):
        if manufacturer not in ['Any', 'AMD', 'Intel']:
            raise ValueError('Invalid manufacturer.')
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or top_n < 1):
            raise ValueError('top_n must be a positive integer or None.')
        def positive(value, name, integer=False):
            if value is None:
                return None
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f'{name} must be numeric.')
            value = float(value)
            if not math.isfinite(value) or value <= 0 or (integer and not value.is_integer()):
                raise ValueError(f'Invalid {name}.')
            return int(value) if integer else value
        max_tdp = positive(max_tdp, 'TDP limit')
        min_cores = positive(min_cores, 'minimum cores', True)
        min_threads = positive(min_threads, 'minimum threads', True)
        min_base = positive(min_base, 'minimum base clock')
        min_boost = positive(min_boost, 'minimum boost clock')
        if min_coverage is not None:
            min_coverage = float(min_coverage)
            if not math.isfinite(min_coverage) or not 0 <= min_coverage <= 100:
                raise ValueError('Coverage must be between 0 and 100.')
        if not isinstance(require_known_boost, (bool, np.bool_)):
            raise ValueError('require_known_boost must be boolean.')
        normalized = normalize_weights(weights)
        weighted_logs = np.log(self.scores / 100).mul(normalized, axis=1).sum(axis=1)
        scores = 100 * np.exp(weighted_logs)
        coverage = self.coverage.mul(normalized, axis=1).sum(axis=1).clip(0, 100)
        validated_weight = sum(normalized[c] for c in CATEGORIES if self.validated[c]) * 100
        error_categories = [c for c in CATEGORIES if self.validated[c] and pd.notna(self.mape[c]) and normalized[c] > 0]
        error_weight = sum(normalized[c] for c in error_categories)
        reference_mape = sum(normalized[c] * self.mape[c] for c in error_categories) / error_weight if error_weight > 0 else np.nan
        candidates = pd.DataFrame({'cpu_key': scores.index, 'personalized_score': scores.values,
            'weighted_historical_coverage_percent': coverage.values}).merge(self.catalog, on='cpu_key', validate='one_to_one')
        candidates['profile'] = profile_name
        candidates['validated_workload_weight_percent'] = validated_weight
        candidates['reference_workload_MAPE_percent'] = reference_mape
        candidates['reference_MAPE_weight_percent'] = error_weight * 100
        candidates['manufacturer_filter'] = manufacturer
        candidates['max_tdp_filter'] = max_tdp
        for c in CATEGORIES:
            candidates[f'weight_{c.lower()}'] = normalized[c]
        if manufacturer != 'Any':
            candidates = candidates[candidates['manufacturer'].eq(manufacturer)]
        if max_tdp is not None:
            candidates = candidates[candidates['reported_tdp_w'].le(max_tdp)]
        for field, limit in [('cores', min_cores), ('threads', min_threads),
                ('base_clock_ghz', min_base), ('boost_clock_ghz', min_boost)]:
            if limit is not None:
                candidates = candidates[candidates[field].notna() & candidates[field].ge(limit)]
        if require_known_boost:
            candidates = candidates[candidates['boost_clock_ghz'].notna()]
        if min_coverage is not None:
            cov = candidates['weighted_historical_coverage_percent']
            candidates = candidates[cov.ge(min_coverage) | np.isclose(cov, min_coverage, rtol=0, atol=1e-9)]
        candidates = candidates.sort_values(['personalized_score', 'cpu_key'], ascending=[False, True]).reset_index(drop=True)
        candidates['candidate_count'] = len(candidates)
        candidates['personalized_rank'] = np.arange(1, len(candidates) + 1)
        candidates['tied_score_rank'] = candidates['personalized_score'].rank(ascending=False, method='min').astype(int)
        cov = candidates['weighted_historical_coverage_percent']
        candidates['historical_evidence_status'] = np.select([np.isclose(cov, 100), cov.ge(75), cov.ge(50)], ['Complete', 'Substantial', 'Partial'], default='Limited')
        candidates['score_gap_from_best_percent'] = (100 * (1 - candidates['personalized_score'] / candidates['personalized_score'].iloc[0]) if not candidates.empty else pd.Series(dtype=float))
        candidates['score_source'] = 'Gradient Boosting prediction'
        candidates['validation_scope'] = 'Individual workload validation only; custom weighted rankings not independently validated'
        return candidates if top_n is None else candidates.head(top_n).copy()

    def check_consistency(self):
        balanced = self.recommend({c: 1 for c in CATEGORIES}, top_n=None)
        check = balanced.merge(self.overall[['cpu_key', 'overall_score']], on='cpu_key', validate='one_to_one')
        if len(check) != len(self.catalog) or len(self.overall) != len(self.catalog) or not np.allclose(check['personalized_score'], check['overall_score'], rtol=1e-8, atol=1e-8):
            raise ValueError('Balanced scores do not match Step 31. Rebuild Step 31 and verify data.')
        for c in CATEGORIES:
            result = self.recommend({c: 1}, top_n=None)
            if not np.allclose(result['personalized_score'], result['cpu_key'].map(self.scores[c])):
                raise ValueError(f'Single-workload consistency failed: {c}')


def ask_choice(prompt, options):
    while True:
        value = input(prompt).strip().lower()
        if value in options:
            return options[value]
        print('Invalid choice. Please try again.')


def ask_number(prompt, *, default=None, minimum=0, maximum=None, integer=False, strict_positive=False):
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            v = float(raw)
            if (not math.isfinite(v) or v < minimum or (strict_positive and v <= 0)
                    or (maximum is not None and v > maximum) or (integer and not v.is_integer())):
                raise ValueError
            return int(v) if integer else v
        except (ValueError, OverflowError):
            print('Invalid number. Enter a value within the requested limits.')


def ask_weights():
    print('\nAssign relative importance to each workload. Enter 0 or leave blank for unused workloads.')
    print('Weights can be any nonnegative numbers; they do not need to total 100.')
    while True:
        weights = {c: ask_number(f'{LABELS[c]} importance: ', default=0) for c in CATEGORIES}
        try:
            normalize_weights(weights)
            return weights
        except ValueError as exc:
            print(exc)


def print_results(rows, engine, weights, top_n):
    print('\nNORMALIZED WORKLOAD WEIGHTS')
    for c, weight in normalize_weights(weights).items():
        print(f'{LABELS[c]}: {weight * 100:.2f}%')
    print('\nPERSONALIZED RECOMMENDATIONS')
    if rows.empty:
        print('No CPUs satisfy all constraints. Try again.')
        return
    print(f'Matching CPUs: {int(rows.iloc[0]["candidate_count"])} | Returned: {len(rows)} of {top_n} requested')
    columns = ['personalized_rank', 'spec_name', 'manufacturer', 'cores', 'threads',
               'base_clock_ghz', 'boost_clock_ghz', 'reported_tdp_w', 'personalized_score',
               'weighted_historical_coverage_percent', 'score_gap_from_best_percent']
    print(rows[columns].round(2).to_string(index=False, na_rep='Unavailable'))
    print('\nEVIDENCE AND LIMITATIONS')
    for _, cpu in rows.iterrows():
        print(f'\n#{cpu["personalized_rank"]} {cpu["spec_name"]}')
        print(f'  Personalized score: {cpu["personalized_score"]:.2f} (100 = training reference)')
        print(f'  Historical evidence: {cpu["historical_evidence_status"]} ({cpu["weighted_historical_coverage_percent"]:.2f}%)')
        print(f'  Validated workload weight: {cpu["validated_workload_weight_percent"]:.2f}%')
        print(f'  Specification status: {cpu["specification_status"]}')
        if cpu['missing_feature_count']:
            print(f'  Missing specifications: {cpu["missing_features"]}')
        if cpu['outside_training_range_count']:
            print(f'  Outside individual training ranges: {cpu["outside_training_range_features"]}')
        for c in CATEGORIES:
            if weights.get(c, 0) > 0:
                key = cpu['cpu_key']
                print(f'  {c}: score {engine.scores.loc[key, c]:.2f}; historical coverage {engine.coverage.loc[key, c]:.2f}%')
    first = rows.iloc[0]
    if pd.notna(first['reference_workload_MAPE_percent']):
        print(f'\nWeighted reference workload MAPE: {first["reference_workload_MAPE_percent"]:.2f}% (covers {first["reference_MAPE_weight_percent"]:.2f}% of preference weight; not personalized prediction error).')
    else:
        print('\nNo reference MAPE for the ranking-validated workloads in these preferences.')

def interactive(engine):
    while True:
        print('\nPERSONALIZED RECOMMENDATION' )
        print(f'Available historical CPU candidates: {len(engine.catalog)}')
        weights = ask_weights()
        print('\nManufacturer: 1. Any  2. AMD  3. Intel')
        brand = ask_choice('Select (1-3): ', {'1': 'Any', '2': 'AMD', '3': 'Intel'})
        max_tdp = ask_number('Maximum reported TDP (W; Enter = no limit): ', strict_positive=True)
        print('\nOptional hardware and evidence constraints (Enter = skip).')
        min_cores = ask_number('Minimum physical cores: ', integer=True, strict_positive=True)
        min_threads = ask_number('Minimum threads: ', integer=True, strict_positive=True)
        min_base = ask_number('Minimum base clock (GHz): ', strict_positive=True)
        min_boost = ask_number('Minimum boost clock (GHz; unknown values excluded if set): ', strict_positive=True)
        min_coverage = ask_number('Minimum weighted historical coverage (0-100%): ', maximum=100)
        known = ask_choice('Require a known boost clock? (y/n, Enter = no): ', {'y': True, 'n': False, '': False})
        top_n = ask_number(f'Number of recommendations (1-{len(engine.catalog)}, Enter = 3): ', default=min(3, len(engine.catalog)), minimum=1, maximum=len(engine.catalog), integer=True)
        constraints = dict(manufacturer=brand, max_tdp=max_tdp, min_cores=min_cores,
            min_threads=min_threads, min_base=min_base, min_boost=min_boost,
            min_coverage=min_coverage, require_known_boost=known, top_n=top_n)
        rows = engine.recommend(weights, **constraints, profile_name='Custom User')
        print_results(rows, engine, weights, top_n)
        export = rows.copy()
        for name, value in constraints.items():
            export[f'user_{name}'] = value
        csv_path = engine.results / 'personalized_user_results.csv'
        json_path = engine.results / 'personalized_user_request.json'
        export.to_csv(csv_path, index=False, encoding='utf-8-sig')
        request = {'raw_weights': weights, 'normalized_weights': normalize_weights(weights).to_dict(),
                   'constraints': constraints, 'matching_candidates': int(rows.iloc[0]['candidate_count']) if not rows.empty else 0,
                   'returned_recommendations': len(rows), 'score_source': 'Gradient Boosting prediction',
                   'status': 'success' if not rows.empty else 'no_matching_cpus'}
        json_path.write_text(json.dumps(request, indent=2, allow_nan=False), encoding='utf-8')
        print(f'\nSaved: {csv_path}\nSaved: {json_path}')
        if not ask_choice('Generate another personalized recommendation? (y/n): ', {'y': True, 'n': False}):
            print('Recommendation session completed.')
            return


def build_analytical_outputs(engine):
    rankings, weight_rows = [], []
    for name, weights in REFERENCE_PROFILES.items():
        rankings.append(engine.recommend(weights, top_n=None, profile_name=name))
        for c, weight in normalize_weights(weights).items():
            weight_rows.append({'profile': name, 'category': c, 'weight': weight, 'weight_percent': weight * 100})
    rankings = pd.concat(rankings, ignore_index=True)
    weights = pd.DataFrame(weight_rows)
    top3 = rankings[rankings['personalized_rank'].le(3)].copy()
    summary = []
    for name in REFERENCE_PROFILES:
        group = rankings[rankings['profile'].eq(name)].sort_values('personalized_rank')
        if len(group) < 2:
            raise ValueError('Reference profile summary requires at least two CPUs.')
        best, second = group.iloc[0], group.iloc[1]
        summary.append({'profile': name, 'best_cpu': best['spec_name'], 'best_score': best['personalized_score'],
            'second_best_cpu': second['spec_name'], 'second_best_score': second['personalized_score'],
            'top_two_score_gap_percent': 100 * (best['personalized_score'] - second['personalized_score']) / best['personalized_score'],
            **{c: best[c] for c in ['weighted_historical_coverage_percent', 'validated_workload_weight_percent',
                'reference_workload_MAPE_percent', 'historical_evidence_status', 'specification_status']}})
    summary = pd.DataFrame(summary)
    # Original fixed cases are retained strictly as regression/audit fixtures.
    examples = [('Software Developer', 'Any', 65), ('Data Scientist', 'Intel', 125),
                ('Content Creator', 'AMD', 105), ('3D Artist', 'Any', 95)]
    filtered = pd.concat([engine.recommend(REFERENCE_PROFILES[name], manufacturer=brand, max_tdp=tdp, profile_name=name) for name, brand, tdp in examples], ignore_index=True)
    custom = engine.recommend(dict(zip(CATEGORIES, [40, 10, 30, 10, 10])), max_tdp=95, profile_name='Custom User')
    if len(rankings) != len(engine.catalog) * len(REFERENCE_PROFILES) or rankings.duplicated(['cpu_key', 'profile']).any():
        raise ValueError('Reference profile ranking grid invalid.')
    if len(top3) != min(3, len(engine.catalog)) * len(REFERENCE_PROFILES) or not np.allclose(weights.groupby('profile')['weight'].sum(), 1):
        raise ValueError('Reference profile validation failed.')
    if not np.isfinite(rankings['personalized_score']).all() or (rankings['personalized_score'] <= 0).any():
        raise ValueError('Invalid personalized scores.')
    outputs = {'personalized_profile_weights.csv': weights, 'personalized_profile_rankings.csv': rankings,
        'personalized_profile_top3.csv': top3, 'personalized_profile_summary.csv': summary,
        'personalized_filtered_examples.csv': filtered, 'personalized_custom_example.csv': custom,
        'personalized_training_ranges.csv': engine.training_ranges,
        'personalized_specification_audit.csv': engine.specification_audit}
    for name, df in outputs.items():
        df.to_csv(engine.results / name, index=False)
        print(f'Saved {name}: {len(df)} rows')
    build_figures(engine.results / 'figures', weights, rankings, top3, summary)
    print('\n========== SUCCESS ==========')
    print(f'CPUs: {len(engine.catalog)} | Profiles: {len(REFERENCE_PROFILES)} | Rankings: {len(rankings)} | Top 3: {len(top3)}')
    print('Balanced and single-workload consistency: PASSED')
    print('CSV files generated: 8 | Visualizations generated: 4')
    print('Model retrained: NO | Model modified: NO')


def build_figures(folder, weights, rankings, top3, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=300, bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 7))
    weights.pivot(index='profile', columns='category', values='weight_percent').reindex(index=list(REFERENCE_PROFILES), columns=CATEGORIES).plot.barh(stacked=True, colormap='Set2', ax=ax)
    ax.set(xlim=(0,100), xlabel='Workload importance (%)', ylabel='User profile', title='CPUWise - Personalized Workload Preferences')
    ax.legend(title='Workload', bbox_to_anchor=(1.02,1), loc='upper left')
    save(fig, 'personalized_profile_weights.png')
    fig, axes = plt.subplots(3, 2, figsize=(16,13))
    for ax, name in zip(axes.flatten(), REFERENCE_PROFILES):
        group = top3[top3['profile'].eq(name)].sort_values('personalized_score')
        bars = ax.barh(group['spec_name'], group['personalized_score'], color=['#C94C4C' if b == 'AMD' else '#4682B4' for b in group['manufacturer']])
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set(xlim=(0, group['personalized_score'].max()*1.2), title=name, xlabel='Personalized performance score')
    fig.suptitle('CPUWise - Top 3 CPUs by User Profile')
    save(fig, 'personalized_profile_top3.png')
    fig, ax = plt.subplots(figsize=(12,7))
    heat = rankings[rankings['cpu_key'].isin(top3['cpu_key'])].pivot(index='cpu_key', columns='profile', values='personalized_rank').reindex(columns=list(REFERENCE_PROFILES))
    sns.heatmap(heat, annot=True, fmt='.0f', cmap='YlGnBu_r', linewidths=.5, ax=ax, cbar_kws={'label':'CPU rank (lower is better)'})
    ax.set(title='CPUWise - CPU Ranking Across User Profiles', xlabel='User profile', ylabel='CPU')
    save(fig, 'personalized_ranking_heatmap.png')
    fig, ax = plt.subplots(figsize=(12,7))
    long = summary.melt(id_vars='profile', value_vars=['weighted_historical_coverage_percent','validated_workload_weight_percent'], var_name='indicator', value_name='percentage')
    long['indicator'] = long['indicator'].replace({'weighted_historical_coverage_percent':'Winner historical coverage','validated_workload_weight_percent':'Validated workload weight'})
    sns.barplot(data=long, y='profile', x='percentage', hue='indicator', ax=ax)
    ax.set(xlim=(0,105), xlabel='Coverage / weight (%)', ylabel='User profile', title='CPUWise - Recommendation Evidence Indicators')
    save(fig, 'personalized_evidence_coverage.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--build-only', action='store_true', help='Reproduce the original analytical reference outputs without prompting.')
    mode.add_argument('--rebuild', action='store_true', help='Reproduce reference outputs before prompting.')
    args = parser.parse_args()
    try:
        engine = PersonalizedEngine()
        if args.build_only or args.rebuild:
            build_analytical_outputs(engine)
        if not args.build_only:
            interactive(engine)
    except (KeyboardInterrupt, EOFError):
        print('\nRecommendation session closed.')
    except FileNotFoundError as exc:
        parser.exit(1, f'Missing required input: {exc}\nRun Step 31 --build-only and Step 32 if their analytical outputs are missing.\n')
    except ValueError as exc:
        parser.exit(1, f'Data/input validation failed: {exc}\n')


if __name__ == '__main__':
    main()
