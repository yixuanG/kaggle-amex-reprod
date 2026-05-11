"""
Amex Default Prediction -- 1st place solution reproduction pipeline.
Adapted for Apple Silicon MPS, chunked loading, train-only CV evaluation.
"""
from __future__ import annotations

import gc, os, sys, time, datetime, warnings
from contextlib import contextmanager
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

warnings.simplefilter("ignore")

# ---------------------------------------------------------------------------
# Config & globals (set by setup_config)
# ---------------------------------------------------------------------------
args = None
ID_NAME = "customer_ID"
LABEL_NAME = "target"
CAT_FEATURES = [
    "B_30", "B_38", "D_114", "D_116", "D_117",
    "D_120", "D_126", "D_63", "D_64", "D_66", "D_68",
]
DEVICE = None
N_CPU = 8


def setup_config(raw_dir="./raw", input_dir="./input", output_dir="./output",
                 seed=42, sample_rate=0.30):
    """Late-init to avoid argparse conflicts."""
    global args, DEVICE, N_CPU
    import random

    class _Args:
        pass
    args = _Args()
    args.raw = raw_dir
    args.root = input_dir
    args.output = output_dir
    args.seed = seed
    args.sample_rate = sample_rate

    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print("Device: Apple Silicon MPS")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(f"Device: CUDA ({torch.cuda.get_device_name()})")
    else:
        DEVICE = torch.device("cpu")
        print("Device: CPU (warning: NN will be slow)")

    N_CPU = min(8, os.cpu_count() or 4)


# ---------------------------------------------------------------------------
#  Metrics
# ---------------------------------------------------------------------------

def amex_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official Amex competition metric (normalized Gini + top-4% recall)."""
    labels = np.column_stack([y_true, y_pred])
    labels = labels[labels[:, 1].argsort()[::-1]]
    weights = np.where(labels[:, 0] == 0, 20, 1)
    cut_vals = labels[np.cumsum(weights) <= int(0.04 * np.sum(weights))]
    top_four = np.sum(cut_vals[:, 0]) / np.sum(labels[:, 0])

    gini = [0, 0]
    for i in [1, 0]:
        labels = np.column_stack([y_true, y_pred])
        labels = labels[labels[:, i].argsort()[::-1]]
        weight = np.where(labels[:, 0] == 0, 20, 1)
        weight_random = np.cumsum(weight / np.sum(weight))
        total_pos = np.sum(labels[:, 0] * weight)
        cum_pos_found = np.cumsum(labels[:, 0] * weight)
        lorentz = cum_pos_found / max(total_pos, 1e-9)
        gini[i] = np.sum((lorentz - weight_random) * weight)

    return 0.5 * (gini[1] / max(gini[0], 1e-9) + top_four)


# ===================================================================
#  STEP 1: Denoise & Sample (train-only)
# ===================================================================

def step1_denoise_and_sample():
    """Chunked CSV -> feather conversion with denoising. Train-only."""
    print("=" * 60)
    print("STEP 1: Denoise & Sample (train-only)")
    print("=" * 60)

    labels = pd.read_csv(f"{args.raw}/train_labels.csv")
    print(f"Total customers: {len(labels):,}")

    np.random.seed(args.seed)
    if args.sample_rate < 1.0:
        sampled_ids = set(
            np.random.choice(
                labels[ID_NAME].values,
                size=int(len(labels) * args.sample_rate),
                replace=False,
            )
        )
        print(f"Sampled {len(sampled_ids):,} customers ({args.sample_rate:.0%})")
    else:
        sampled_ids = set(labels[ID_NAME].values)
    del labels

    d63_map = {"CR": 0, "XZ": 1, "XM": 2, "CO": 3, "CL": 4, "XL": 5}
    _d64_defaults = {np.nan: -1, "O": 0, "-1": 1, "R": 2, "U": 3}

    csv_path = f"{args.raw}/train_data.csv"
    feather_path = f"{args.root}/train.feather"

    if os.path.exists(feather_path):
        print(f"  {feather_path} already exists, skipping.")
        return sampled_ids

    print(f"\nProcessing {csv_path} ({os.path.getsize(csv_path)/1e9:.1f} GB) ...")
    chunk_size = 300_000

    is_first_chunk = True
    for chunk in tqdm(
        pd.read_csv(csv_path, chunksize=chunk_size), desc="  denoising chunks"
    ):
        chunk = chunk[chunk[ID_NAME].isin(sampled_ids)]
        if len(chunk) == 0:
            continue

        # encode D_63
        chunk["D_63"] = chunk["D_63"].map(d63_map).astype(np.int8)
        # encode D_64
        chunk["D_64"] = chunk["D_64"].apply(lambda t: _d64_defaults.get(t, -1)).astype(np.int8)
        # multiply numerics x100 and floor
        for col in chunk.columns:
            if col not in (ID_NAME, "S_2", "D_63", "D_64"):
                chunk[col] = np.floor(chunk[col].fillna(0) * 100)

        if is_first_chunk:
            chunk.to_feather(feather_path)
            is_first_chunk = False
        else:
            existing = pd.read_feather(feather_path)
            pd.concat([existing, chunk], ignore_index=True).to_feather(feather_path)
            del existing

    print(f"  -> saved {feather_path} ({os.path.getsize(feather_path)/1e6:.1f} MB)")
    gc.collect()
    print("Step 1 complete.\n")
    return sampled_ids


# ===================================================================
#  STEP 2: Manual Feature Engineering (train-only)
# ===================================================================

def one_hot_encoding(df, cols, is_drop=True):
    for col in cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=f"oneHot_{col}")
            df = pd.concat([df, dummies], axis=1)
    if is_drop:
        df.drop([c for c in cols if c in df.columns], axis=1, inplace=True)
    return df


def cat_feature_agg(df, cat_features_list, lastk: Optional[int]):
    one_hot_cols = [c for c in df.columns if "oneHot" in c]
    if lastk is None:
        num_agg = df.groupby(ID_NAME, sort=False)[one_hot_cols].agg(["mean", "std", "sum", "last"])
        cat_agg = df.groupby(ID_NAME, sort=False)[cat_features_list].agg(["last", "nunique"])
    else:
        num_agg = df.groupby(ID_NAME, sort=False)[one_hot_cols].agg(["mean", "std", "sum"])
        cat_agg = df.groupby(ID_NAME, sort=False)[cat_features_list].agg(["nunique"])
    num_agg.columns = ["_".join(x) for x in num_agg.columns]
    cat_agg.columns = ["_".join(x) for x in cat_agg.columns]
    count_agg = df.groupby(ID_NAME, sort=False)[["S_2"]].agg(["count"])
    count_agg.columns = ["_".join(x) for x in count_agg.columns]
    return pd.concat([num_agg, cat_agg, count_agg], axis=1).reset_index()


def num_feature_agg(df, num_features, lastk: Optional[int]):
    if len(num_features) > 0 and num_features[0].startswith("rank_"):
        num_agg = df.groupby(ID_NAME, sort=False)[num_features].agg(["last"])
    else:
        aggs = ["mean", "std", "min", "max", "sum"] if lastk is not None else \
               ["mean", "std", "min", "max", "sum", "last"]
        num_agg = df.groupby(ID_NAME, sort=False)[num_features].agg(aggs)
    num_agg.columns = ["_".join(x) for x in num_agg.columns]
    if len(num_features) > 0 and not num_features[0].startswith("rank_"):
        for col in num_agg.columns:
            num_agg[col] = num_agg[col] // 0.01
    return num_agg.reset_index()


def diff_feature_agg(df, num_features, lastk: Optional[int]):
    diff_cols = [f"diff_{c}" for c in num_features]
    cids = df[ID_NAME].values
    diff_df = df.groupby(ID_NAME)[num_features].diff().add_prefix("diff_")
    diff_df.insert(0, ID_NAME, cids)
    aggs = ["mean", "std", "min", "max", "sum"] if lastk is not None else \
           ["mean", "std", "min", "max", "sum", "last"]
    num_agg = diff_df.groupby(ID_NAME, sort=False)[diff_cols].agg(aggs)
    num_agg.columns = ["_".join(x) for x in num_agg.columns]
    for col in num_agg.columns:
        num_agg[col] = num_agg[col] // 0.01
    return num_agg.reset_index()


def step2_manual_features():
    """Generate 9 feature sets from raw time series via aggregation."""
    print("=" * 60)
    print("STEP 2: Manual Feature Engineering (train-only)")
    print("=" * 60)

    df = pd.read_feather(f"{args.root}/train.feather")
    print(f"Train shape: {df.shape}")

    all_cols = [c for c in df.columns if c not in (ID_NAME, "S_2")]
    cat_features_list = [c for c in CAT_FEATURES if c in df.columns]
    num_features_list = [c for c in all_cols if c not in cat_features_list]

    # fill NaN in S_/P_ columns
    for col in df.columns:
        if ("S_" in col or "P_" in col) and col != "S_2":
            df[col] = df[col].fillna(0)

    # --- Full history features ---
    df_oh = one_hot_encoding(df.copy(), cat_features_list, is_drop=False)

    fp = f"{args.root}/cat_feature.feather"
    if not os.path.exists(fp):
        cat_df = cat_feature_agg(df_oh, cat_features_list, None)
        cat_df.to_feather(fp)
        print(f"  cat_feature: {cat_df.shape}")
    del cat_df
    gc.collect()

    fp = f"{args.root}/num_feature.feather"
    if not os.path.exists(fp):
        num_df = num_feature_agg(df, num_features_list, None)
        num_df.to_feather(fp)
        print(f"  num_feature: {num_df.shape}")
    del num_df
    gc.collect()

    fp = f"{args.root}/diff_feature.feather"
    if not os.path.exists(fp):
        diff_df = diff_feature_agg(df, num_features_list, None)
        diff_df.to_feather(fp)
        print(f"  diff_feature: {diff_df.shape}")
    del diff_df
    gc.collect()

    del df_oh

    # --- Last-K features ---
    for lastk, label in [(3, "last3"), (6, "last6")]:
        df_k = df.copy()
        df_k["rank"] = df_k.groupby(ID_NAME)["S_2"].rank(ascending=False)
        df_k = df_k[df_k["rank"] <= lastk].reset_index(drop=True)
        df_k = df_k.drop(["rank"], axis=1)
        print(f"  last {lastk} shape: {df_k.shape}")

        df_k_oh = one_hot_encoding(df_k.copy(), cat_features_list, is_drop=False)

        # cat feature (only for last3, per original)
        if lastk == 3:
            fp = f"{args.root}/last3_cat_feature.feather"
            if not os.path.exists(fp):
                cat_k = cat_feature_agg(df_k_oh, cat_features_list, lastk)
                cat_k = cat_k.add_prefix("last3_")
                cat_k.rename(columns={f"last3_{ID_NAME}": ID_NAME}, inplace=True)
                cat_k.to_feather(fp)
                print(f"  last3_cat_feature: {cat_k.shape}")
            del cat_k
            gc.collect()

        fp = f"{args.root}/{label}_num_feature.feather"
        if not os.path.exists(fp):
            num_k = num_feature_agg(df_k, num_features_list, lastk)
            num_k = num_k.add_prefix(f"{label}_")
            num_k.rename(columns={f"{label}_{ID_NAME}": ID_NAME}, inplace=True)
            num_k.to_feather(fp)
            print(f"  {label}_num_feature: {num_k.shape}")
        del num_k
        gc.collect()

        if lastk == 3:
            fp = f"{args.root}/last3_diff_feature.feather"
            if not os.path.exists(fp):
                diff_k = diff_feature_agg(df_k, num_features_list, lastk)
                diff_k = diff_k.add_prefix("last3_")
                diff_k.rename(columns={f"last3_{ID_NAME}": ID_NAME}, inplace=True)
                diff_k.to_feather(fp)
                print(f"  last3_diff_feature: {diff_k.shape}")
            del diff_k
            gc.collect()

        del df_k, df_k_oh
        gc.collect()

    # --- Rank features ---
    cids = df[ID_NAME].values

    fp = f"{args.root}/rank_num_feature.feather"
    if not os.path.exists(fp):
        rank_df = df.groupby(ID_NAME)[num_features_list].rank(pct=True).add_prefix("rank_")
        rank_df.insert(0, ID_NAME, cids)
        rank_num_cols = [f"rank_{c}" for c in num_features_list]
        num_r = num_feature_agg(rank_df, rank_num_cols, None)
        num_r.to_feather(fp)
        print(f"  rank_num_feature: {num_r.shape}")
    del num_r
    gc.collect()

    fp = f"{args.root}/ym_rank_num_feature.feather"
    if not os.path.exists(fp):
        df["ym"] = df["S_2"].apply(lambda x: x[:7])
        ym_rank_df = df.groupby("ym")[num_features_list].rank(pct=True).add_prefix("ym_rank_")
        ym_rank_num_cols = [f"ym_rank_{c}" for c in num_features_list]
        ym_rank_df.insert(0, ID_NAME, cids)
        num_ym = num_feature_agg(ym_rank_df, ym_rank_num_cols, None)
        num_ym.to_feather(fp)
        print(f"  ym_rank_num_feature: {num_ym.shape}")
    del num_ym, ym_rank_df
    gc.collect()

    del df
    gc.collect()
    print("Step 2 complete.\n")


# ===================================================================
#  STEP 3: Series LGB OOF features
# ===================================================================

def step3_series_lgb():
    """Train a preliminary LGB on raw series data; OOF preds become features."""
    print("=" * 60)
    print("STEP 3: Series Feature (LGB OOF)")
    print("=" * 60)

    train = pd.read_feather(f"{args.root}/train.feather")
    train_y = pd.read_csv(f"{args.raw}/train_labels.csv")
    sampled_ids = set(train[ID_NAME].unique())
    train_y = train_y[train_y[ID_NAME].isin(sampled_ids)]
    train = train.merge(train_y, how="left", on=ID_NAME)

    print(f"Train shape: {train.shape}")

    lgb_config = {
        "lgb_params": {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting": "dart",
            "max_depth": -1,
            "num_leaves": 64,
            "learning_rate": 0.035,
            "bagging_freq": 5,
            "bagging_fraction": 0.7,
            "feature_fraction": 0.7,
            "min_data_in_leaf": 256,
            "max_bin": 63,
            "min_data_in_bin": 256,
            "tree_learner": "serial",
            "boost_from_average": "false",
            "lambda_l1": 0.1,
            "lambda_l2": 30,
            "num_threads": N_CPU,
            "verbosity": 1,
        },
        "feature_name": [c for c in train.columns
                         if c not in (ID_NAME, LABEL_NAME, "S_2")],
        "rounds": 4500,
        "early_stopping_rounds": 100,
        "verbose_eval": 50,
        "folds": 5,
        "seed": args.seed,
    }

    _lgb_cv_only(train, lgb_config, gkf=True, run_id="LGB_with_series_feature")

    del train, train_y
    gc.collect()
    print("Step 3 complete.\n")


# ===================================================================
#  STEP 4: Feature Combine
# ===================================================================

def step4_feature_combine():
    """Merge all feature sets; prepare NN inputs with GreedyFindBin."""
    print("=" * 60)
    print("STEP 4: Feature Combine")
    print("=" * 60)

    # --- merge OOF targets ---
    oof_path = f"{args.output}/LGB_with_series_feature/oof.csv"
    if not os.path.exists(oof_path):
        print("  WARNING: No series OOF found. Creating dummy target features.")
        # Create dummy with train labels
        train_y = pd.read_csv(f"{args.raw}/train_labels.csv")
        train = pd.read_feather(f"{args.root}/train.feather")
        sampled_ids = set(train[ID_NAME].unique())
        train_y = train_y[train_y[ID_NAME].isin(sampled_ids)]

        def pad_target_dummy(x):
            t = np.zeros(13)
            t[-len(x):] = train_y.loc[train_y[ID_NAME] == x[ID_NAME].values[0], LABEL_NAME].values[0] if len(x) > 0 else 0
            return list(t)

        # Simplified: just use mean target
        global_mean = train_y[LABEL_NAME].mean()
        def pad_target(x):
            t = np.ones(13) * global_mean
            t[:-len(x)] = np.nan
            return list(t)

        tmp = train.groupby(ID_NAME, sort=False)["S_2"].agg(lambda x: pad_target(x))
        tmp = pd.DataFrame(tmp.tolist(), columns=[f"target{i}" for i in range(1, 14)])
        tmp.index = train.groupby(ID_NAME, sort=False)["S_2"].count().index
        tmp = tmp.reset_index()
        del train, train_y
    else:
        oof = pd.read_csv(oof_path)

        def pad_target(x):
            t = np.zeros(13)
            t[:-len(x)] = np.nan
            t[-len(x):] = x
            return list(t)

        tmp = oof.groupby(ID_NAME, sort=False)["target"].agg(lambda x: pad_target(x))
        tmp = pd.DataFrame(tmp.tolist(), columns=[f"target{i}" for i in range(1, 14)])
        tmp[ID_NAME] = oof.groupby(ID_NAME, sort=False)["target"].count().index
        gc.collect()

    # --- merge all manual features ---
    feature_sets = [
        "cat", "num", "diff", "rank_num",
        "last3_cat", "last3_num", "last3_diff",
        "last6_num", "ym_rank_num",
    ]

    dfs = []
    for fn in feature_sets:
        fp = f"{args.root}/{fn}_feature.feather"
        if not os.path.exists(fp):
            print(f"  WARNING: {fp} not found, skipping.")
            continue
        if len(dfs) == 0:
            dfs.append(pd.read_feather(fp))
        else:
            dfs.append(pd.read_feather(fp).drop([ID_NAME], axis=1))
        if "last" in fn:
            prefix = "_".join(fn.split("_")[:-1]) + "_"
            dfs[-1] = dfs[-1].add_prefix(prefix)

    dfs.append(tmp)
    df_all = pd.concat(dfs, axis=1)
    # deduplicate columns (some feature sets may produce overlapping names)
    dup_cols = df_all.columns[df_all.columns.duplicated()].tolist()
    if dup_cols:
        print(f"  Warning: {len(dup_cols)} duplicate columns found, dropping dupes.")
        df_all = df_all.loc[:, ~df_all.columns.duplicated()]
    print(f"All features shape: {df_all.shape}")
    df_all.to_feather(f"{args.root}/all_feature.feather")

    n_train = pd.read_feather(f"{args.root}/train.feather")[ID_NAME].nunique()
    print(f"Train customers: {n_train}, All features rows: {len(df_all)}")

    del df_all, dfs
    gc.collect()

    # --- prepare NN series data ---
    df_nn = pd.read_feather(f"{args.root}/train.feather")
    df_nn = df_nn.drop(["S_2"], axis=1)
    df_nn = one_hot_encoding(df_nn, [c for c in CAT_FEATURES if c in df_nn.columns], is_drop=True)

    for col in tqdm(df_nn.columns, desc="  scaling nn_series"):
        if col != ID_NAME:
            df_nn[col] = df_nn[col] / 100
            df_nn[col] = df_nn[col].fillna(0)

    df_nn.to_feather(f"{args.root}/nn_series.feather")
    del df_nn
    gc.collect()

    # --- prepare NN all-feature with GreedyFindBin ---
    def greedy_find_bin(distinct_values, counts, num_distinct_values,
                        max_bin, total_cnt, min_data_in_bin=3):
        bin_upper_bound = []
        assert max_bin > 0

        if num_distinct_values <= max_bin:
            cur_cnt_inbin = 0
            for i in range(num_distinct_values - 1):
                cur_cnt_inbin += counts[i]
                if cur_cnt_inbin >= min_data_in_bin:
                    bin_upper_bound.append((distinct_values[i] + distinct_values[i + 1]) / 2.0)
                    cur_cnt_inbin = 0
            cur_cnt_inbin += counts[num_distinct_values - 1]
            bin_upper_bound.append(float("Inf"))
        else:
            if min_data_in_bin > 0:
                max_bin = min(max_bin, total_cnt // min_data_in_bin)
                max_bin = max(max_bin, 1)
            mean_bin_size = total_cnt / max_bin
            rest_bin_cnt = max_bin
            rest_sample_cnt = total_cnt
            is_big = [False] * num_distinct_values
            for i in range(num_distinct_values):
                if counts[i] >= mean_bin_size:
                    is_big[i] = True
                    rest_bin_cnt -= 1
                    rest_sample_cnt -= counts[i]
            mean_bin_size = rest_sample_cnt / max(rest_bin_cnt, 1)
            upper_bounds = [float("Inf")] * max_bin
            lower_bounds = [float("Inf")] * max_bin

            bin_cnt = 0
            lower_bounds[bin_cnt] = distinct_values[0]
            cur_cnt_inbin = 0
            for i in range(num_distinct_values - 1):
                if not is_big[i]:
                    rest_sample_cnt -= counts[i]
                cur_cnt_inbin += counts[i]

                if (is_big[i] or cur_cnt_inbin >= mean_bin_size or
                    (is_big[i + 1] and cur_cnt_inbin >= max(1.0, mean_bin_size * 0.5))):
                    upper_bounds[bin_cnt] = distinct_values[i]
                    bin_cnt += 1
                    lower_bounds[bin_cnt] = distinct_values[i + 1]
                    if bin_cnt >= max_bin - 1:
                        break
                    cur_cnt_inbin = 0
                    if not is_big[i]:
                        rest_bin_cnt -= 1
                        mean_bin_size = rest_sample_cnt / max(rest_bin_cnt, 1)

            for i in range(bin_cnt - 1):
                bin_upper_bound.append((upper_bounds[i] + lower_bounds[i + 1]) / 2.0)
            bin_upper_bound.append(float("Inf"))
        return bin_upper_bound

    dfs_nn = []
    for fn in feature_sets:
        fp = f"{args.root}/{fn}_feature.feather"
        if not os.path.exists(fp):
            continue
        if len(dfs_nn) == 0:
            dfs_nn.append(pd.read_feather(fp))
        else:
            dfs_nn.append(pd.read_feather(fp).drop([ID_NAME], axis=1))
        if "last" in fn:
            prefix = "_".join(fn.split("_")[:-1]) + "_"
            dfs_nn[-1] = dfs_nn[-1].add_prefix(prefix)

    for df_bin in tqdm(dfs_nn, desc="  binning features"):
        for col in df_bin.columns:
            if col != ID_NAME:
                vc = df_bin[col].value_counts().sort_index()
                bins = greedy_find_bin(vc.index.values, vc.values, len(vc), 255, vc.sum())
                df_bin[col] = np.digitize(df_bin[col], [-np.inf] + bins)
                df_bin.loc[df_bin[col] == len(bins) + 1, col] = 0
                max_val = df_bin[col].max()
                if max_val > 0:
                    df_bin[col] = df_bin[col] / max_val

    tmp_nn = tmp.fillna(0)
    dfs_nn.append(tmp_nn)
    df_nn_all = pd.concat(dfs_nn, axis=1)
    dup_cols_nn = df_nn_all.columns[df_nn_all.columns.duplicated()].tolist()
    if dup_cols_nn:
        print(f"  Warning: {len(dup_cols_nn)} duplicate columns in NN features, dropping.")
        df_nn_all = df_nn_all.loc[:, ~df_nn_all.columns.duplicated()]
    df_nn_all.to_feather(f"{args.root}/nn_all_feature.feather")
    print(f"NN all feature shape: {df_nn_all.shape}")
    del df_nn_all, dfs_nn, tmp, tmp_nn
    gc.collect()
    print("Step 4 complete.\n")


# ===================================================================
#  STEP 5: LGB Main Models
# ===================================================================

def step5_lgb_main():
    """Train two main LightGBM-DART models."""
    print("=" * 60)
    print("STEP 5: LGB Main Models")
    print("=" * 60)

    df = pd.read_feather(f"{args.root}/all_feature.feather")
    train_y = pd.read_csv(f"{args.raw}/train_labels.csv")
    sampled_ids = set(df[ID_NAME].unique())
    train_y = train_y[train_y[ID_NAME].isin(sampled_ids)]

    train = df.copy()
    train[LABEL_NAME] = train_y[LABEL_NAME].values
    del df
    gc.collect()

    base_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting": "dart",
        "max_depth": -1,
        "num_leaves": 64,
        "learning_rate": 0.035,
        "bagging_freq": 5,
        "bagging_fraction": 0.75,
        "feature_fraction": 0.05,
        "min_data_in_leaf": 256,
        "max_bin": 63,
        "min_data_in_bin": 256,
        "tree_learner": "serial",
        "boost_from_average": "false",
        "lambda_l1": 0.1,
        "lambda_l2": 30,
        "num_threads": N_CPU,
        "verbosity": 1,
    }

    exclude_patterns = ["skew", "kurt", "sub_mean", "div_mean"]

    # Model 1: without target features
    features_1 = [
        c for c in train.columns
        if c not in (ID_NAME, LABEL_NAME, "S_2")
        and not any(p in c for p in exclude_patterns)
        and "target" not in c
    ]
    print(f"Model 1 features: {len(features_1)}")
    config_1 = {
        "lgb_params": base_params.copy(),
        "feature_name": features_1,
        "rounds": 4500,
        "early_stopping_rounds": 100,
        "verbose_eval": 50,
        "folds": 5,
        "seed": args.seed,
    }
    _lgb_cv_only(train, config_1, run_id="LGB_with_manual_feature")

    # Model 2: with target features
    features_2 = [
        c for c in train.columns
        if c not in (ID_NAME, LABEL_NAME, "S_2")
        and not any(p in c for p in exclude_patterns)
    ]
    print(f"Model 2 features: {len(features_2)}")
    config_2 = {
        "lgb_params": base_params.copy(),
        "feature_name": features_2,
        "rounds": 4500,
        "early_stopping_rounds": 100,
        "verbose_eval": 50,
        "folds": 5,
        "seed": args.seed,
    }
    _lgb_cv_only(train, config_2, run_id="LGB_with_manual_feature_and_series_oof")

    del train, train_y
    gc.collect()
    print("Step 5 complete.\n")


# ===================================================================
#  STEP 6: Neural Network (GRU)
# ===================================================================

class Amodel(nn.Module):
    def __init__(self, series_dim, feature_dim, target_num, hidden_num, hidden_dim,
                 drop_rate=0.5, use_series_oof=False):
        super().__init__()
        self.use_series_oof = use_series_oof
        self.input_series_block = nn.Sequential(
            nn.Linear(series_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.input_feature_block = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
        )
        self.gru_series = nn.GRU(
            hidden_dim, hidden_dim, batch_first=True, bidirectional=True
        )

        hidden_layers = []
        for _ in range(hidden_num - 1):
            hidden_layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(drop_rate),
                nn.LeakyReLU(),
            ])
        self.hidden_feature_block = nn.Sequential(*hidden_layers)

        out_dim = 3 * hidden_dim if use_series_oof else 2 * hidden_dim
        self.output_block = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, target_num),
            nn.Sigmoid(),
        )

    def batch_gru(self, series, mask):
        # Avoid pack_padded_sequence (segfaults on macOS MPS/threading),
        # use regular GRU forward and extract last valid output per sequence.
        output, _ = self.gru_series(series)  # (B, T, 2*H) bidirectional
        node_num = mask.sum(dim=-1).long() - 1  # index of last valid timestep
        node_num = torch.clamp(node_num, min=0)
        batch_indices = torch.arange(series.size(0), device=series.device)
        return output[batch_indices, node_num]  # (B, 2*H)

    def forward(self, data):
        x1 = self.input_series_block(data["batch_series"])
        x1 = self.batch_gru(x1, data["batch_mask"])
        if self.use_series_oof:
            x2 = self.input_feature_block(data["batch_feature"])
            x2 = self.hidden_feature_block(x2)
            x = torch.cat([x1, x2], dim=1)
            y = self.output_block(x)
        else:
            y = self.output_block(x1)
        return y


class TaskDataset(Dataset):
    def __init__(self, df_series, df_feature, uidxs, df_y=None):
        self.df_series = df_series
        self.df_feature = df_feature
        self.df_y = df_y
        self.uidxs = uidxs

    def __len__(self):
        return len(self.uidxs)

    def __getitem__(self, index):
        i1, i2, idx = self.uidxs[index]
        series = self.df_series.iloc[i1 : i2 + 1, 1:].values
        if series.ndim == 1:
            series = series.reshape(-1, 1)
        feature = self.df_feature.loc[idx].values[1:].astype(np.float32)
        # Complement features (matching original: 1 - x + 0.001 for non-zero values)
        feature_ = feature.copy()
        feature_[feature_ != 0] = 1.0 - feature_[feature_ != 0] + 0.001
        item = {
            "SERIES": series,
            "FEATURE": np.concatenate([feature, feature_]),
        }
        if self.df_y is not None:
            item["LABEL"] = self.df_y.loc[idx, [LABEL_NAME]].values
        return item

    @staticmethod
    def collate_fn(batch):
        batch_size = len(batch)
        _, series_dim = batch[0]["SERIES"].shape
        feature_dim = batch[0]["FEATURE"].shape[0]

        batch_series = torch.zeros((batch_size, 13, series_dim))
        batch_mask = torch.zeros((batch_size, 13))
        batch_feature = torch.zeros((batch_size, feature_dim))
        batch_y = torch.zeros((batch_size, 1))

        for i, item in enumerate(batch):
            v = item["SERIES"]
            batch_series[i, : v.shape[0], :] = torch.tensor(v).float()
            batch_mask[i, : v.shape[0]] = 1.0
            batch_feature[i] = torch.tensor(item["FEATURE"]).float()
            if "LABEL" in item:
                batch_y[i] = torch.tensor(item["LABEL"]).float()

        return {
            "batch_series": batch_series,
            "batch_mask": batch_mask,
            "batch_feature": batch_feature,
            "batch_y": batch_y,
        }


class Adam12Scheduler:
    def __init__(self):
        self._cur_optimizer = None

    def schedule(self, net, epoch, epochs):
        if epoch <= 4:
            lr = 100e-5
        elif epoch <= 8:
            lr = 10e-5
        else:
            lr = 1e-5
        if self._cur_optimizer is None:
            self._cur_optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        return self._cur_optimizer, lr

    def step(self, net, epoch, epochs):
        optimizer, lr = self.schedule(net, epoch, epochs)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return [pg["lr"] for pg in optimizer.param_groups]


def _nn_cv_only(train_data, model_class, config, use_series_oof, run_id):
    """Train NN with CV, save OOF predictions. No test prediction."""
    output_path = f"{args.output}/{run_id}/"
    os.makedirs(output_path, exist_ok=True)

    epochs = config["epochs"]
    patience = config["patience"]
    batch_size = config["batch_size"]
    folds = config["folds"]
    seed = config["seed"]

    train_series, train_feature, train_y, train_series_idx = train_data

    oof = train_y[[ID_NAME]].copy()
    oof["fold"] = -1
    oof[LABEL_NAME] = 0.0

    log = open(f"{output_path}/train.log", "w", buffering=1)
    log.write(f"{config}\n")
    all_valid_metric = []

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    series_dim = train_series.shape[1] - 1  # minus customer_ID
    feature_dim = train_feature.shape[1] - 1  # minus customer_ID

    for fold, (trn_index, val_index) in enumerate(
        skf.split(train_y, train_y[LABEL_NAME])
    ):
        train_ds = TaskDataset(
            train_series, train_feature,
            [train_series_idx[i] for i in trn_index], train_y,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
            collate_fn=TaskDataset.collate_fn, num_workers=0,
        )
        valid_ds = TaskDataset(
            train_series, train_feature,
            [train_series_idx[i] for i in val_index], train_y,
        )
        valid_loader = DataLoader(
            valid_ds, batch_size=batch_size, shuffle=False, drop_last=False,
            collate_fn=TaskDataset.collate_fn, num_workers=0,
        )

        model = model_class(
            series_dim, feature_dim * 2, 1, 3, 128,
            use_series_oof=use_series_oof,
        ).to(DEVICE)

        scheduler = Adam12Scheduler()
        optimizer = scheduler.schedule(model, 0, epochs)[0]
        loss_fn = nn.BCELoss()

        best_valid_metric = 0.0
        not_improve_epochs = 0

        for epoch in range(epochs):
            np.random.seed(666 * epoch)
            train_loss = 0.0
            train_num = 0
            scheduler.step(model, epoch, epochs)
            model.train()

            bar = tqdm(train_loader, desc=f"  fold{fold} ep{epoch}")
            for data in bar:
                optimizer.zero_grad()
                for k in data:
                    data[k] = data[k].to(DEVICE)
                y = data["batch_y"]
                outputs = model(data)
                loss = loss_fn(outputs, y)
                if torch.isnan(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("clipnorm", 1))
                optimizer.step()
                train_num += data["batch_feature"].shape[0]
                train_loss += data["batch_feature"].shape[0] * loss.item()
                bar.set_description(f"  fold{fold} ep{epoch} loss:{loss.item():.4f}")

            train_loss /= max(train_num, 1)

            # validation
            model.eval()
            valid_preds = []
            for data in tqdm(valid_loader, desc=f"  val fold{fold} ep{epoch}", leave=False):
                for k in data:
                    data[k] = data[k].to(DEVICE)
                with torch.no_grad():
                    outputs = model(data)
                valid_preds.append(outputs.detach().cpu().numpy())

            valid_preds = np.concatenate(valid_preds).reshape(-1)
            valid_y_true = train_y.loc[val_index, LABEL_NAME].values
            valid_mean = float(np.mean(valid_preds))
            valid_metric = amex_metric(valid_y_true, valid_preds)

            if valid_metric > best_valid_metric:
                torch.save(model.state_dict(), f"{output_path}/fold{fold}.ckpt")
                not_improve_epochs = 0
                best_valid_metric = valid_metric
                log.write(
                    f"[epoch {epoch}] lr:{optimizer.param_groups[0]['lr']:.6f} "
                    f"loss:{train_loss:.6f} metric:{valid_metric:.6f} mean:{valid_mean:.6f}\n"
                )
                print(f"  fold{fold} ep{epoch} metric={valid_metric:.6f} *")
            else:
                not_improve_epochs += 1
                if not_improve_epochs >= patience:
                    break

        # reload best and compute final OOF
        state_dict = torch.load(
            f"{output_path}/fold{fold}.ckpt",
            map_location=DEVICE, weights_only=True,
        )
        model = model_class(
            series_dim, feature_dim * 2, 1, 3, 128,
            use_series_oof=use_series_oof,
        ).to(DEVICE)
        model.load_state_dict(state_dict)
        model.eval()

        valid_preds = []
        for data in tqdm(valid_loader, desc=f"  final fold{fold}", leave=False):
            for k in data:
                data[k] = data[k].to(DEVICE)
            with torch.no_grad():
                outputs = model(data)
            valid_preds.append(outputs.detach().cpu().numpy())

        valid_preds = np.concatenate(valid_preds).reshape(-1)
        valid_y_true = train_y.loc[val_index, LABEL_NAME].values
        valid_metric = amex_metric(valid_y_true, valid_preds)
        log.write(f"[fold {fold}] best metric: {valid_metric:.6f}\n")
        print(f"  fold{fold} best: {valid_metric:.6f}")

        all_valid_metric.append(valid_metric)
        oof.loc[val_index, LABEL_NAME] = valid_preds
        oof.loc[val_index, "fold"] = fold

        # cleanup
        del model, optimizer, train_loader, valid_loader
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    mean_valid_metric = np.mean(all_valid_metric)
    log.write(f"all valid mean metric: {mean_valid_metric:.6f}\n")
    print(f"  CV mean metric: {mean_valid_metric:.6f}")
    oof.to_csv(f"{output_path}/oof.csv", index=False)
    log.close()

    return oof, mean_valid_metric


def step6_nn_train():
    """Train two NN models (GRU-based). Uses CPU (MPS segfaults on macOS)."""
    global DEVICE
    print("=" * 60)
    print("STEP 6: Neural Network Training (CPU)")
    print("=" * 60)
    DEVICE = torch.device("cpu")

    df_series = pd.read_feather(f"{args.root}/nn_series.feather")
    y = pd.read_csv(f"{args.raw}/train_labels.csv")
    sampled_ids = set(df_series[ID_NAME].unique())
    y = y[y[ID_NAME].isin(sampled_ids)].reset_index(drop=True)

    # Compute series indices per customer
    df_tmp = df_series.copy()
    df_tmp["idx"] = df_tmp.index
    series_idx = df_tmp.groupby(ID_NAME, sort=False)["idx"].agg(["min", "max"])
    series_idx["feature_idx"] = np.arange(len(series_idx))
    del df_tmp

    df_feature = pd.read_feather(f"{args.root}/nn_all_feature.feather")

    # Ensure indices align
    train_idx = series_idx.values[: y.shape[0]]

    nn_config = {
        "epochs": 5,  # reduced for feasibility
        "smoothing": 0.001,
        "clipnorm": 1,
        "patience": 50,  # reduced
        "lr": 3e-4,
        "batch_size": 256,
        "folds": 3,  # reduced for feasibility
        "seed": args.seed,
    }

    # Model 1: GRU only (no feature MLP branch)
    print("\n--- NN Model 1: GRU series only ---")
    _nn_cv_only(
        [df_series, df_feature, y, train_idx],
        Amodel, nn_config, use_series_oof=False,
        run_id="NN_with_series_feature",
    )

    # Model 2: GRU + feature MLP
    print("\n--- NN Model 2: GRU + features ---")
    _nn_cv_only(
        [df_series, df_feature, y, train_idx],
        Amodel, nn_config, use_series_oof=True,
        run_id="NN_with_series_and_all_feature",
    )

    del df_series, df_feature, y
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    print("Step 6 complete.\n")


# ===================================================================
#  STEP 7: Ensemble & Evaluation
# ===================================================================

def step7_ensemble():
    """Ensemble OOF predictions from all models; evaluate and visualize."""
    print("=" * 60)
    print("STEP 7: Ensemble & Evaluation")
    print("=" * 60)

    oof_files = {
        "LGB_manual": f"{args.output}/LGB_with_manual_feature/oof.csv",
        "LGB_series_oof": f"{args.output}/LGB_with_manual_feature_and_series_oof/oof.csv",
        "NN_series": f"{args.output}/NN_with_series_feature/oof.csv",
        "NN_series_all": f"{args.output}/NN_with_series_and_all_feature/oof.csv",
    }

    weights = {
        "LGB_manual": 0.30,
        "LGB_series_oof": 0.35,
        "NN_series": 0.15,
        "NN_series_all": 0.10,
    }

    available = {}
    for name, fp in oof_files.items():
        if os.path.exists(fp):
            o = pd.read_csv(fp)
            available[name] = o
            print(f"  {name}: {o.shape[0]} rows, weight={weights[name]}")
        else:
            print(f"  {name}: MISSING")

    if not available:
        print("ERROR: No model OOF files found. Run training steps first.")
        return None

    # Renormalize weights for available models
    total_w = sum(weights[n] for n in available)
    for n in available:
        weights[n] = weights[n] / total_w

    # --- Ensemble OOF ---
    train_y = pd.read_csv(f"{args.raw}/train_labels.csv")
    oof_ens = None
    for name, oof_df in available.items():
        oof_df = oof_df.merge(train_y[[ID_NAME]], on=ID_NAME, how="inner")
        if oof_ens is None:
            oof_ens = oof_df[[ID_NAME]].copy()
            oof_ens["prediction"] = oof_df[LABEL_NAME] * weights[name]
        else:
            oof_ens["prediction"] += oof_df[LABEL_NAME] * weights[name]

    oof_ens = oof_ens.merge(train_y, on=ID_NAME, how="inner")
    true_col = f"{LABEL_NAME}_y" if f"{LABEL_NAME}_y" in oof_ens.columns else LABEL_NAME
    final_metric = amex_metric(
        oof_ens[true_col].values, oof_ens["prediction"].values
    )

    print(f"\n{'='*60}")
    print(f"FINAL ENSEMBLE CV METRIC: {final_metric:.6f}")
    print(f"{'='*60}")

    # --- Per-model metrics ---
    print("\nPer-model OOF metrics:")
    for name, oof_df in available.items():
        oof_df = oof_df.merge(train_y, on=ID_NAME, how="inner")
        # After merge: true label is always target_y (or target), prediction is target_x
        true_col = f"{LABEL_NAME}_y" if f"{LABEL_NAME}_y" in oof_df.columns else LABEL_NAME
        pred_col = f"{LABEL_NAME}_x" if f"{LABEL_NAME}_x" in oof_df.columns else LABEL_NAME
        m = amex_metric(oof_df[true_col].values, oof_df[pred_col].values)
        print(f"  {name}: {m:.6f} (weight={weights[name]:.3f})")

    # --- Visualizations ---
    _make_visualizations(oof_ens, available, weights, final_metric, train_y)

    # Save ensemble OOF
    oof_ens.to_csv(f"{args.output}/ensemble_oof.csv", index=False)
    print(f"\nEnsemble OOF saved to {args.output}/ensemble_oof.csv")
    print("Step 7 complete.\n")
    return final_metric


def _make_visualizations(oof_ens, available_models, weights, final_metric, train_y):
    """Generate evaluation plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        roc_curve, auc, precision_recall_curve, average_precision_score,
        roc_auc_score,
    )

    vis_dir = f"{args.output}/visualizations"
    os.makedirs(vis_dir, exist_ok=True)

    label_col = f"{LABEL_NAME}_y" if f"{LABEL_NAME}_y" in oof_ens.columns else LABEL_NAME
    y_true = oof_ens[label_col].values
    y_pred = oof_ens["prediction"].values

    # ---- Figure 1: ROC + PR + Distribution ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, lw=2, label=f"Ensemble (AUC={roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # PR
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    axes[1].plot(recall, precision, lw=2, label=f"Ensemble (AP={ap:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Distribution
    for label_val, color, label_name in [(0, "steelblue", "Non-default"), (1, "crimson", "Default")]:
        mask = y_true == label_val
        axes[2].hist(y_pred[mask], bins=50, alpha=0.5, color=color,
                     label=label_name, density=True)
    axes[2].set_xlabel("Predicted Probability")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Prediction Distribution by Class")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(f"{vis_dir}/evaluation_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {vis_dir}/evaluation_curves.png")

    # ---- Figure 2: Lorenz / Gain curve ----
    fig, ax = plt.subplots(figsize=(8, 6))

    for label_val, color, label_name in [(0, "steelblue", "Non-default"), (1, "crimson", "Default")]:
        sorted_idx = np.argsort(y_pred)[::-1]
        sorted_labels = y_true[sorted_idx]
        weights_arr = np.where(sorted_labels == 0, 20, 1)
        cum_pos = np.cumsum((sorted_labels == label_val) * weights_arr)
        cum_pos = cum_pos / cum_pos[-1]
        ax.plot(np.linspace(0, 1, len(cum_pos)), cum_pos,
                color=color, label=f"{label_name} captured")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    ax.set_xlabel("Fraction of Population (weighted)")
    ax.set_ylabel("Fraction of Positives Captured")
    ax.set_title("Lorenz Curve (Weighted by Amex weights)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(f"{vis_dir}/lorenz_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {vis_dir}/lorenz_curve.png")

    # ---- Figure 3: Per-model comparison ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    model_names = []
    model_scores = []
    for name, oof_df in available_models.items():
        oof_df = oof_df.merge(train_y, on=ID_NAME, how="inner")
        true_col = f"{LABEL_NAME}_y" if f"{LABEL_NAME}_y" in oof_df.columns else LABEL_NAME
        pred_col = f"{LABEL_NAME}_x" if f"{LABEL_NAME}_x" in oof_df.columns else LABEL_NAME
        m = amex_metric(oof_df[true_col].values, oof_df[pred_col].values)
        model_names.append(name)
        model_scores.append(m)

    # Bar chart
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"][:len(model_names)]
    bars = axes[0].bar(model_names, model_scores, color=colors)
    axes[0].axhline(y=final_metric, color="red", linestyle="--",
                    label=f"Ensemble: {final_metric:.6f}")
    axes[0].set_ylabel("Amex Metric")
    axes[0].set_title("Per-Model vs Ensemble Performance")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=45)
    for bar, score in zip(bars, model_scores):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f"{score:.6f}", ha="center", va="bottom", fontsize=9)

    # Weight pie
    wedges, texts, autotexts = axes[1].pie(
        [weights[n] for n in model_names],
        labels=model_names,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
    )
    axes[1].set_title("Ensemble Weights")

    plt.tight_layout()
    fig.savefig(f"{vis_dir}/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {vis_dir}/model_comparison.png")

    # ---- Figure 4: Metrics summary ----
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    summary_text = (
        f"AMEX Default Prediction -- Ensemble Results\n"
        f"{'='*55}\n\n"
        f"Final Amex Metric:  {final_metric:.6f}\n"
        f"ROC AUC:             {roc_auc:.6f}\n"
        f"Avg Precision:       {ap:.6f}\n\n"
        f"Ensemble Composition:\n"
    )
    for name, score in zip(model_names, model_scores):
        summary_text += f"  {name}:  {score:.6f}  (w={weights[name]:.3f})\n"

    summary_text += f"\nDefault rate: {y_true.mean():.4f}\n"
    summary_text += f"Customers:    {len(y_true):,}\n"

    ax.text(0.1, 0.5, summary_text, fontsize=11, fontfamily="monospace",
            verticalalignment="center")
    fig.savefig(f"{vis_dir}/metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {vis_dir}/metrics_summary.png")


# ===================================================================
#  LGB Training Helper (CV only, no test prediction)
# ===================================================================

def _lgb_cv_only(train, config, gkf=False, run_id=None):
    """Train LightGBM with CV. Save OOF only (no submission).
    Supports checkpoint resume: skips folds that already have .ckpt files."""
    output_path = f"{args.output}/{run_id}/"
    os.makedirs(output_path, exist_ok=True)

    features = config["feature_name"]
    params = config["lgb_params"]
    params["seed"] = config["seed"]
    rounds = config["rounds"]
    verbose = config["verbose_eval"]
    early_stopping_rounds = config["early_stopping_rounds"]
    folds = config["folds"]
    seed = config["seed"]

    # Build fold splits (must be deterministic from seed)
    if gkf:
        tmp = train[[ID_NAME, LABEL_NAME]].drop_duplicates(ID_NAME).reset_index(drop=True)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        split_orig = skf.split(tmp, tmp[LABEL_NAME])
        split = []
        for trn_index, val_index in split_orig:
            trn_uids = tmp.loc[trn_index, ID_NAME].values
            val_uids = tmp.loc[val_index, ID_NAME].values
            split.append((
                train.loc[train[ID_NAME].isin(trn_uids)].index,
                train.loc[train[ID_NAME].isin(val_uids)].index,
            ))
    else:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        split = list(skf.split(train, train[LABEL_NAME]))

    # Check for existing oof.csv — fully complete
    if os.path.exists(f"{output_path}/oof.csv"):
        print(f"  {run_id} oof.csv exists, loading complete results.")
        oof = pd.read_csv(f"{output_path}/oof.csv")
        train_y = pd.read_csv(f"{args.raw}/train_labels.csv")
        oof = oof.merge(train_y, on=ID_NAME, how="inner")
        m = amex_metric(oof[LABEL_NAME].values, oof[f"{LABEL_NAME}_x"].values
                        if f"{LABEL_NAME}_x" in oof.columns
                        else oof[LABEL_NAME].values)
        return oof, m

    # Check which folds already have checkpoints
    completed_folds = set()
    for fold in range(folds):
        if os.path.exists(f"{output_path}/fold{fold}.ckpt"):
            completed_folds.add(fold)
    if completed_folds:
        print(f"  Resuming {run_id}: folds {sorted(completed_folds)} already done, "
              f"{folds - len(completed_folds)} remaining")

    oof = train[[ID_NAME]].copy()
    oof[LABEL_NAME] = 0.0
    all_valid_metric = []

    for fold, (trn_index, val_index) in enumerate(split):
        if fold in completed_folds:
            # Load existing checkpoint to generate OOF predictions
            model = lgb.Booster(model_file=f"{output_path}/fold{fold}.ckpt")
            valid_preds = model.predict(
                train.loc[val_index, features],
                num_iteration=model.best_iteration,
            )
            fold_metric = amex_metric(
                train.loc[val_index, LABEL_NAME].values, valid_preds
            )
            print(f"  fold {fold}: {fold_metric:.6f} (from checkpoint)")
        else:
            trn_data = lgb.Dataset(
                train.loc[trn_index, features],
                label=train.loc[trn_index, LABEL_NAME],
            )
            val_data = lgb.Dataset(
                train.loc[val_index, features],
                label=train.loc[val_index, LABEL_NAME],
            )

            callbacks = [
                lgb.early_stopping(early_stopping_rounds),
                lgb.log_evaluation(verbose),
            ]
            model = lgb.train(
                params,
                train_set=trn_data,
                num_boost_round=rounds,
                valid_sets=[trn_data, val_data],
                valid_names=["training", "valid_1"],
                callbacks=callbacks,
            )
            model.save_model(f"{output_path}/fold{fold}.ckpt")

            valid_preds = model.predict(
                train.loc[val_index, features],
                num_iteration=model.best_iteration,
            )
            fold_metric = amex_metric(
                train.loc[val_index, LABEL_NAME].values, valid_preds
            )
            print(f"  fold {fold}: {fold_metric:.6f}")

        oof.loc[val_index, LABEL_NAME] = valid_preds
        all_valid_metric.append(fold_metric)

    mean_valid_metric = float(np.mean(all_valid_metric))
    global_metric = amex_metric(
        train[LABEL_NAME].values, oof[LABEL_NAME].values
    )
    print(f"  CV mean: {mean_valid_metric:.6f}, global: {global_metric:.6f}")

    oof.to_csv(f"{output_path}/oof.csv", index=False)
    return oof, mean_valid_metric


# ===================================================================
#  Main entry point
# ===================================================================

STEPS = {
    "1": ("Denoise & Sample", step1_denoise_and_sample),
    "2": ("Manual Features", step2_manual_features),
    "3": ("Series LGB OOF", step3_series_lgb),
    "4": ("Feature Combine", step4_feature_combine),
    "5": ("LGB Main Models", step5_lgb_main),
    "6": ("NN Training", step6_nn_train),
    "7": ("Ensemble & Evaluate", step7_ensemble),
}

if __name__ == "__main__":
    import argparse as _ap

    _parser = _ap.ArgumentParser(description="Amex Pipeline")
    _parser.add_argument("--step", type=str, default=None,
                         help="Run specific step(s), e.g. '1' or '1,2,3'")
    _parser.add_argument("--start", type=int, default=1,
                         help="Start from step N")
    _parser.add_argument("--sample-rate", type=float, default=0.30,
                         help="Fraction of customers")
    _parser.add_argument("--skip-nn", action="store_true",
                         help="Skip NN training")
    _parser.add_argument("--raw", type=str, default="./raw")
    _parser.add_argument("--input", type=str, default="./input")
    _parser.add_argument("--output", type=str, default="./output")
    _opts, _ = _parser.parse_known_args()

    setup_config(
        raw_dir=_opts.raw, input_dir=_opts.input, output_dir=_opts.output,
        sample_rate=_opts.sample_rate,
    )

    if _opts.step:
        step_list = [s.strip() for s in _opts.step.split(",")]
    else:
        step_list = [str(i) for i in range(_opts.start, 8)
                     if not (_opts.skip_nn and i == 6)]

    t_total = datetime.datetime.now()
    for s in step_list:
        if s in STEPS:
            name, func = STEPS[s]
            t0 = datetime.datetime.now()
            func()
            dt = (datetime.datetime.now() - t0).total_seconds()
            print(f"  Step {s} ({name}): {dt:.0f}s\n")
        else:
            print(f"Unknown step: {s}")

    print(f"\n{'='*60}")
    print(f"Pipeline done. Total: {(datetime.datetime.now() - t_total).total_seconds():.0f}s")
    print(f"{'='*60}")
