"""Standalone FINRA screening pilot; never changes optimizer eligibility.
Run beside scan_early_redemptions.py. FINRA data is for retrospective audit only.
Use only in accordance with FINRA's data terms. A call date is not proof of exercise.
"""
import argparse
import ast
import random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def labels():
    tree = ast.parse((ROOT / 'scan_early_redemptions.py').read_text())
    names = {'EARLY_REDEMPTIONS', 'NOT_REDEEMED_EARLY'}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    out[target.id] = ast.literal_eval(node.value)
    return out['EARLY_REDEMPTIONS'], out['NOT_REDEEMED_EARLY']


def inputs(full, seed):
    import scan_early_redemptions as scanner
    bonds, sample_end, _ = scanner.read_last_bond_observations(scanner.DEFAULT_BONDS)
    if full:
        wrds = scanner.read_wrds(scanner.REFERENCE)
        result, _ = scanner.scan(bonds, wrds, sample_end,
                                 pd.Period(scanner.START_MONTH, 'M'),
                                 pd.Period(scanner.END_MONTH, 'M'))
        return result
    early, other = labels()
    rng = random.Random(seed)
    available = set(bonds.cusip)
    overlap = set(early) & set(other)
    selected = []
    for group, label in [(early, 'redeemed'), (other, 'not_redeemed')]:
        for cusip in rng.sample(sorted((set(group) & available) - overlap), 10):
            selected.append({'cusip': cusip, 'manual_label': label,
                             'manual_redemption_date': early[cusip][0] if label == 'redeemed' else None})
    result = pd.DataFrame(selected).merge(bonds[['cusip', 'DATE', 'MATURITY']], on='cusip', validate='one_to_one')
    result['last_observed_month'] = result.DATE.dt.to_period('M').astype(str)
    result['contractual_maturity'] = result.MATURITY
    return result.drop(columns=['DATE', 'MATURITY'])


def retrieve(cache, refresh):
    if cache.exists() and not refresh:
        print('Using cached FINRA reference data:', cache)
        return pd.read_csv(cache, dtype={'cusip': str})
    from openbb import obb
    result = obb.finra.fixedincome.bonds(bond_type='CA', include_matured=True, provider='finra')
    data = result.to_df().reset_index(drop=False)
    if data.empty or not {'cusip', 'call_date', 'is_callable', 'maturity_date', 'last_trade_date'} <= set(data.columns):
        raise RuntimeError(f'FINRA response empty or missing expected fields: {list(data.columns)}')
    data.to_csv(cache, index=False)
    return data


def classify(row):
    if row['match_status'] != 'both':
        return 'NOT_FOUND'
    if row['finra_duplicate']:
        return 'AMBIGUOUS_REFERENCE'
    call = pd.to_datetime(row.get('finra_call_date'), errors='coerce')
    maturity = pd.to_datetime(row.get('contractual_maturity'), errors='coerce')
    finra_maturity = pd.to_datetime(row.get('finra_maturity_date'), errors='coerce')
    trade = pd.to_datetime(row.get('finra_last_trade_date'), errors='coerce')
    last = pd.Period(row['last_observed_month'], 'M')
    if pd.notna(maturity) and pd.notna(finra_maturity) and maturity.date() != finra_maturity.date():
        return 'MATURITY_MISMATCH'
    if pd.isna(maturity):
        maturity = finra_maturity
    if str(row.get('finra_is_callable')).lower() in {'false', 'n', 'no', '0', '0.0'}:
        return 'NON_CALLABLE'
    if pd.isna(call) or pd.isna(maturity):
        return 'MISSING_CALL_OR_MATURITY'
    if call >= maturity:
        return 'CALL_NOT_BEFORE_MATURITY'
    if call.to_period('M') not in (last, last + 1):
        return 'CALL_DATE_NOT_ALIGNED'
    if pd.notna(trade) and trade.to_period('M') > call.to_period('M'):
        return 'LATER_TRADE_REVIEW'
    return 'LIKELY_REDEEMED'


def audit(targets, reference):
    required = {'cusip', 'call_date', 'is_callable', 'maturity_date', 'last_trade_date'}
    if not required <= set(reference):
        raise ValueError(f'Missing reference columns: {required - set(reference)}')
    ref = reference[[c for c in ['cusip', 'issuer_name', 'call_date', 'is_callable', 'maturity_date', 'last_trade_date'] if c in reference]].copy()
    ref['cusip'] = ref.cusip.astype('string').str.strip().str.upper()
    ref = ref.drop_duplicates()
    ref['duplicate'] = ref.cusip.duplicated(keep=False)
    ref = ref.drop_duplicates('cusip').rename(columns=lambda c: c if c == 'cusip' else 'finra_' + c)
    result = targets.merge(ref, on='cusip', how='left', indicator='match_status', validate='one_to_one')
    result['screen_status'] = result.apply(classify, axis=1)
    if 'manual_label' in result:
        result['manual_month_matches_finra'] = pd.to_datetime(result.manual_redemption_date, errors='coerce').dt.to_period('M').eq(pd.to_datetime(result.finra_call_date, errors='coerce').dt.to_period('M')).where(result.manual_label.eq('redeemed') & result.finra_call_date.notna())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Scan all unaudited candidates, instead of 20 known bonds')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--cache', type=Path, default=ROOT / 'finra_reference_cache.csv')
    args = parser.parse_args()
    targets = inputs(args.full, args.seed)
    out = ROOT / ('finra_full_results' if args.full else 'finra_pilot_results')
    out.mkdir(exist_ok=True)
    targets.to_csv(out / 'sample.csv', index=False)
    result = audit(targets, retrieve(args.cache, args.refresh))
    result.to_csv(out / 'all_results.csv', index=False)
    flagged = result.screen_status.eq('LIKELY_REDEEMED')
    result.loc[flagged].to_csv(out / 'likely_early_redeemed.csv', index=False)
    result.loc[~flagged].to_csv(out / 'remaining_investigation.csv', index=False)
    print(result[[c for c in ['cusip', 'manual_label', 'last_observed_month', 'manual_redemption_date', 'finra_call_date', 'screen_status'] if c in result]].to_string(index=False))
    if not args.full:
        print('\nPilot comparison (unresolved is not a verified negative):')
        print(pd.crosstab(result.manual_label, result.screen_status).to_string())
        print('Flagged by manual label:', result.groupby('manual_label').screen_status.apply(lambda s: s.eq('LIKELY_REDEEMED').sum()).to_dict())
    print('\nOutput:', out)


if __name__ == '__main__':
    main()
