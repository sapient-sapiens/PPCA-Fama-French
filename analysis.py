import os
import sys
import math
from typing import List, Tuple, Dict
from datetime import datetime

import numpy as np
from model import PPCA 

def _parse_header_start_index(lines: List[str], must_contain: str) -> int:
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(',') and must_contain in s:
            return idx
    raise ValueError(f"Header line containing '{must_contain}' not found")


def load_25_portfolios_monthly(csv_path: str) -> Tuple[np.ndarray, List[str], List[Tuple[int, int]]]:
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    header_idx = _parse_header_start_index(lines, 'SMALL LoBM')
    header = lines[header_idx].strip()
    col_names = [c.strip() for c in header.split(',')]
    if len(col_names) != 26:
        raise ValueError(f"Unexpected number of columns: {len(col_names)} (expected 26 including empty date header)")

    portfolio_names = col_names[1:]
    data_lines = lines[header_idx + 1 :]

    yymm_keys: List[Tuple[int, int]] = []
    data_values: List[List[float]] = []

    for raw in data_lines:
        s = raw.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(',')]
        if len(parts) != 26:
            break
        date_token = parts[0]
        try:
            dt = datetime.strptime(date_token, '%Y%m')
            key = (dt.year, dt.month)
        except ValueError:
            break

        row_vals: List[float] = []
        for v in parts[1:]:
            if v == '':
                row_vals.append(np.nan)
                continue
            try:
                x = float(v)
            except ValueError:
                row_vals.append(np.nan)
                continue
            if x <= -99.0:
                row_vals.append(np.nan)
            else:
                row_vals.append(x / 100.0)
        if len(row_vals) != 25:
            break

        yymm_keys.append(key)
        data_values.append(row_vals)

    returns = np.asarray(data_values, dtype=float)
    return returns, portfolio_names, yymm_keys


def load_ff_weekly_aggregate_monthly(csv_path: str) -> Tuple[np.ndarray, List[str], List[Tuple[int, int]]]:
    factor_names = ['Mkt-RF', 'SMB', 'HML', 'RF']

    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    header_idx = _parse_header_start_index(lines, 'Mkt-RF')
    data_lines = lines[header_idx + 1 :]

    month_to_weeklies: Dict[Tuple[int, int], List[List[float]]] = {}

    for raw in data_lines:
        s = raw.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(',')]
        if len(parts) < 5:
            break
        date_token = parts[0]
        try:
            dt = datetime.strptime(date_token, '%Y%m%d')
            key = (dt.year, dt.month)
        except ValueError:
            break

        vals: List[float] = []
        good_row = True
        for v in parts[1:5]:
            if v == '':
                vals.append(np.nan)
                continue
            try:
                x = float(v)
            except ValueError:
                good_row = False
                break
            if x <= -99.0:
                vals.append(np.nan)
            else:
                vals.append(x / 100.0)
        if not good_row:
            continue

        if key not in month_to_weeklies:
            month_to_weeklies[key] = []
        month_to_weeklies[key].append(vals)

    keys_sorted = sorted(month_to_weeklies.keys())
    monthly: List[List[float]] = []
    for key in keys_sorted:
        W = np.asarray(month_to_weeklies[key], dtype=float)
        W_filled = np.where(np.isnan(W), 0.0, W)
        compounded = np.prod(1.0 + W_filled, axis=0) - 1.0
        monthly.append(list(compounded))

    return np.asarray(monthly, dtype=float), factor_names, keys_sorted


def align_on_months(
    a_matrix: np.ndarray,
    a_keys: List[Tuple[int, int]],
    b_matrix: np.ndarray,
    b_keys: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    a_index = {k: i for i, k in enumerate(a_keys)}
    b_index = {k: i for i, k in enumerate(b_keys)}
    common = sorted(set(a_index.keys()).intersection(b_index.keys()))
    a_al = np.asarray([a_matrix[a_index[k]] for k in common], dtype=float)
    b_al = np.asarray([b_matrix[b_index[k]] for k in common], dtype=float)
    return a_al, b_al, common


def time_train_test_split(n_samples: int, train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    n_train = max(1, int(math.floor(n_samples * train_ratio)))
    idx = np.arange(n_samples)
    return idx[:n_train], idx[n_train:]


def mean_impute_train_test(
    X: np.ndarray,
    idx_train: np.ndarray,
    idx_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    X_train = X[idx_train].copy()
    X_test = X[idx_test].copy()
    train_means = np.nanmean(X_train, axis=0)
    train_means = np.where(np.isnan(train_means), 0.0, train_means)
    inds = np.where(np.isnan(X_train))
    if inds[0].size > 0:
        X_train[inds] = np.take(train_means, inds[1])
    inds = np.where(np.isnan(X_test))
    if inds[0].size > 0:
        X_test[inds] = np.take(train_means, inds[1])
    return X_train, X_test


def compute_correlations(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    def standardize(M: np.ndarray) -> np.ndarray:
        M_centered = M - np.nanmean(M, axis=0, keepdims=True)
        std = np.nanstd(M_centered, axis=0, ddof=0, keepdims=True)
        std = np.where(std == 0.0, 1.0, std)
        return M_centered / std

    A_s = standardize(A)
    B_s = standardize(B)
    C = (A_s.T @ B_s) / A.shape[0]
    return C


def ols_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    Xtr = np.column_stack([np.ones(X_train.shape[0]), X_train])
    Xte = np.column_stack([np.ones(X_test.shape[0]), X_test])
    beta, *_ = np.linalg.lstsq(Xtr, y_train, rcond=None)
    return Xte @ beta


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    y_mean = np.mean(y_true)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _key_to_str(key: Tuple[int, int]) -> str:
    return f"{key[0]}-{key[1]:02d}"


def _write_csv(path: str, header: List[str], rows: List[List[object]]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')


def main() -> None:
    base_dir = os.path.dirname(__file__)
    portfolios_path = os.path.join(base_dir, '25_Portfolios_5x5.csv')
    ff_weekly_path = os.path.join(base_dir, 'F-F_Research_Data_Factors_weekly.csv')

    port_ret_monthly, portfolio_names, port_keys = load_25_portfolios_monthly(portfolios_path)
    ff_monthly, ff_names, ff_keys = load_ff_weekly_aggregate_monthly(ff_weekly_path)

    port_al, ff_al, keys = align_on_months(port_ret_monthly, port_keys, ff_monthly, ff_keys)
    if port_al.shape[0] == 0:
        print('No overlapping months between portfolios and Fama-French factors.')
        return

    rf = ff_al[:, ff_names.index('RF')]
    excess_returns = port_al - rf[:, None]

    n_samples = excess_returns.shape[0]
    idx_train, idx_test = time_train_test_split(n_samples, train_ratio=0.8)

    exr_train, exr_test = mean_impute_train_test(excess_returns, idx_train, idx_test)

    X_train = exr_train.T
    X_test = exr_test.T

    d = X_train.shape[0]
    k = 3
    ppca = PPCA(d=d, k=k, iter=200)
    ppca.fit(X_train)

    Z_train = ppca.predict(X_train).T
    Z_test = ppca.predict(X_test).T

    ff_excess = ff_al[:, :3]
    ff_train = ff_excess[idx_train]
    ff_test = ff_excess[idx_test]

    corr_mat = compute_correlations(Z_train, ff_train)

    r2_ff: List[float] = []
    r2_ppca: List[float] = []

    for j in range(exr_train.shape[1]):
        y_tr = exr_train[:, j]
        y_te = exr_test[:, j]
        yhat_ff = ols_fit_predict(ff_train, y_tr, ff_test)
        r2_ff.append(r2_score(y_te, yhat_ff))
        yhat_pp = ols_fit_predict(Z_train, y_tr, Z_test)
        r2_ppca.append(r2_score(y_te, yhat_pp))

    r2_ff = np.asarray(r2_ff, dtype=float)
    r2_ppca = np.asarray(r2_ppca, dtype=float)

    first_key = keys[0]
    last_key = keys[-1]
    print('==== Data Overview ====')
    print(f"Common months: {len(keys)}  ({first_key[0]}-{first_key[1]:02d} to {last_key[0]}-{last_key[1]:02d})")
    print(f"Train months: {idx_train.size}, Test months: {idx_test.size}")
    print(f"Portfolios: {len(portfolio_names)}; Factors: {', '.join(ff_names)}")
    print()

    print('==== PPCA vs Fama-French (Train) ====',)
    print('Correlation between PPCA factors (rows) and FF factors (cols: Mkt-RF, SMB, HML):')
    for i in range(k):
        row = ' '.join([f"{corr_mat[i, j]: .3f}" for j in range(3)])
        print(f"z{i+1}: {row}")
    print()

    def summarize(name: str, arr: np.ndarray) -> None:
        print(f"{name} OOS R^2 across 25 portfolios:")
        print(f"  mean={np.nanmean(arr):.4f}  median={np.nanmedian(arr):.4f}  min={np.nanmin(arr):.4f}  max={np.nanmax(arr):.4f}")

    print('==== Out-of-sample Performance (Test) ====')
    summarize('FF (3 factors)', r2_ff)
    summarize(f'PPCA ({k} factors)', r2_ppca)

    gains = r2_ppca - r2_ff
    order = np.argsort(gains)
    print()
    print('Top 5 portfolios where PPCA beats FF (by OOS R^2):')
    for idx in order[::-1][:5]:
        print(f"  {portfolio_names[idx]}: ΔR²={gains[idx]:+.4f}  (FF={r2_ff[idx]:.4f}, PPCA={r2_ppca[idx]:.4f})")
    print('Bottom 5 portfolios (PPCA underperforms FF):')
    for idx in order[:5]:
        print(f"  {portfolio_names[idx]}: ΔR²={gains[idx]:+.4f}  (FF={r2_ff[idx]:.4f}, PPCA={r2_ppca[idx]:.4f})")

    dates_all = [_key_to_str(kv) for kv in keys]
    dates_train = [dates_all[i] for i in idx_train]
    dates_test = [dates_all[i] for i in idx_test]

    corr_path = os.path.join(base_dir, 'ppca_ff_correlations.csv')
    corr_header = ['ppca_factor'] + ff_names[:3]
    corr_rows: List[List[object]] = []
    for i in range(k):
        row = [f'z{i+1}'] + [f'{corr_mat[i, j]:.6f}' for j in range(3)]
        corr_rows.append(row)
    _write_csv(corr_path, corr_header, corr_rows)

    r2_path = os.path.join(base_dir, 'oos_r2_by_portfolio.csv')
    r2_header = ['portfolio', 'r2_ff', 'r2_ppca', 'delta']
    r2_rows: List[List[object]] = []
    for j, name in enumerate(portfolio_names):
        r2_rows.append([name, f'{r2_ff[j]:.6f}', f'{r2_ppca[j]:.6f}', f'{gains[j]:+.6f}'])
    _write_csv(r2_path, r2_header, r2_rows)

    ztr_path = os.path.join(base_dir, 'latent_ppca_train.csv')
    zte_path = os.path.join(base_dir, 'latent_ppca_test.csv')
    z_header = ['date'] + [f'z{i+1}' for i in range(k)]
    ztr_rows = [[dates_train[t]] + [f'{Z_train[t, i]:.10f}' for i in range(k)] for t in range(Z_train.shape[0])]
    zte_rows = [[dates_test[t]] + [f'{Z_test[t, i]:.10f}' for i in range(k)] for t in range(Z_test.shape[0])]
    _write_csv(ztr_path, z_header, ztr_rows)
    _write_csv(zte_path, z_header, zte_rows)

    ftr_path = os.path.join(base_dir, 'ff_factors_train.csv')
    fte_path = os.path.join(base_dir, 'ff_factors_test.csv')
    f_header = ['date'] + ff_names
    ff_tr_full = ff_al[idx_train]
    ff_te_full = ff_al[idx_test]
    ftr_rows = [[dates_train[t]] + [f'{ff_tr_full[t, j]:.10f}' for j in range(ff_tr_full.shape[1])] for t in range(ff_tr_full.shape[0])]
    fte_rows = [[dates_test[t]] + [f'{ff_te_full[t, j]:.10f}' for j in range(ff_te_full.shape[1])] for t in range(ff_te_full.shape[0])]
    _write_csv(ftr_path, f_header, ftr_rows)
    _write_csv(fte_path, f_header, fte_rows)

    exr_tr_path = os.path.join(base_dir, 'excess_returns_train.csv')
    exr_te_path = os.path.join(base_dir, 'excess_returns_test.csv')
    exr_header = ['date'] + portfolio_names
    exr_tr_rows = [[dates_train[t]] + [f'{exr_train[t, j]:.10f}' for j in range(exr_train.shape[1])] for t in range(exr_train.shape[0])]
    exr_te_rows = [[dates_test[t]] + [f'{exr_test[t, j]:.10f}' for j in range(exr_test.shape[1])] for t in range(exr_test.shape[0])]
    _write_csv(exr_tr_path, exr_header, exr_tr_rows)
    _write_csv(exr_te_path, exr_header, exr_te_rows)

    np.savez(
        os.path.join(base_dir, 'ppca_model.npz'),
        W=ppca.w,
        sigma=np.asarray(ppca.sigma),
        mean=ppca.mean,
        k=np.asarray(k),
        d=np.asarray(d),
    )
    for p in [corr_path, r2_path, ztr_path, zte_path, ftr_path, fte_path, exr_tr_path, exr_te_path, os.path.join(base_dir, 'ppca_model.npz')]:
        print(f"  - {os.path.basename(p)}")


if __name__ == '__main__':
    main()
