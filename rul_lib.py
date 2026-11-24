"""
rul_lib.py -- shared implementation for the C-MAPSS FD001 remaining-useful-life study.

Research question
-----------------
Does temporal attention add value beyond a parsimonious CNN-LSTM that uses
last-state pooling, particularly on late-life engine windows?

Contents
--------
1. Configuration and reproducibility helpers
2. Data download, preparation, windowing, and the fixed validation selection set
3. The configurable network (CNN / LSTM / CNN-LSTM; last / mean / attention pooling)
4. Training with early stopping, checkpointing, and a run cache (safe to re-run)
5. Evaluation: metrics, Ridge baseline, paired engine-cluster bootstrap, selection rule
6. Representation extraction and linear probes

Protocol decisions (declared before any test-set result was produced)
---------------------------------------------------------------------
* Engine-level 80/20 split (random_state=42). Scaler fitted on training engines only.
* Targets are min(RUL, cap) / cap during training; predictions are converted back
  to cycles. Early stopping uses every validation-engine window (scaled MSE).
* Model selection uses a FIXED truncated validation set: several cut points per
  validation engine, each scored on its last 30-cycle window against UNCAPPED RUL.
* Selection rule (parsimony): among candidates, take the one with the fewest
  parameters whose mean validation RMSE is within one seed-to-seed SD of the best.
* Cap rule: keep cap 125 unless cap 100 beats it by more than the cap-125 seed SD.
* The official test set is touched only in notebook 04, after choices are locked.
"""

import copy
import json
import os
import random
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# 1. Configuration
# --------------------------------------------------------------------------- #
QUICK = os.environ.get("RUL_QUICK", "0") == "1"      # smoke-test mode only (3 epochs); never use for results
WINDOW = 30
BATCH_SIZE = 128
MAX_EPOCHS = 3 if QUICK else 50                      # proposal: 50-epoch limit
PATIENCE = 7
LEARNING_RATE = 1e-3
SEEDS = (42, 123, 2026)
SPLIT_SEED = 42
SELECTION_SEED = 2026
CUTS_PER_ENGINE = 16
SELECTION_RUL_RANGE = (7, 150)                       # mirrors the official test range
DEVICE = torch.device(os.environ.get("RUL_DEVICE", "cpu"))   # CPU: tiny models, reproducible
# Thread limits are configured by the calling notebook before importing this
# module.  Interop threads can only be set once in a Python process, so this
# module must not unconditionally change them during import.
WORKDIR = Path(os.environ.get("RUL_WORKDIR", "rul_project"))
DATA_DIR = WORKDIR / "data" / "cmapss"
OUT = WORKDIR / "outputs"
CKPT = OUT / "checkpoints"
RUNS = OUT / "runs"
for _d in (DATA_DIR, OUT, CKPT, RUNS):
    _d.mkdir(parents=True, exist_ok=True)

DATA_URL = ("https://phm-datasets.s3.amazonaws.com/NASA/"
            "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip")

COLUMNS = (["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)]
           + [f"sensor_{i}" for i in range(1, 22)])
RUL_BINS = [0, 30, 60, 90, 120, 150]


def set_seed(seed):
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def config_summary():
    return {"torch": torch.__version__, "device": str(DEVICE), "quick_mode": QUICK,
            "window": WINDOW, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "learning_rate": LEARNING_RATE, "seeds": SEEDS,
            "workdir": str(WORKDIR.resolve())}


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def load_json(path):
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- #
# 2. Data
# --------------------------------------------------------------------------- #
def ensure_data():
    """Return the folder containing the FD001 files, downloading them if needed.

    If the download is blocked, place train_FD001.txt, test_FD001.txt and
    RUL_FD001.txt inside rul_project/data/cmapss/ and re-run.
    """
    found = next(DATA_DIR.rglob("train_FD001.txt"), None)
    if found is None:
        import requests
        print("Downloading C-MAPSS data ...")
        response = requests.get(DATA_URL, timeout=120)
        response.raise_for_status()
        archive = DATA_DIR / "cmapss.zip"
        archive.write_bytes(response.content)
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA_DIR)
        inner = next(DATA_DIR.rglob("CMAPSSData.zip"))
        with zipfile.ZipFile(inner) as z:
            z.extractall(DATA_DIR)
        found = next(DATA_DIR.rglob("train_FD001.txt"))
    return found.parent


def _read_table(path):
    df = pd.read_csv(path, sep=r"\s+", header=None).dropna(axis=1, how="all")
    df.columns = COLUMNS
    return df


def load_fd001():
    """Return (train_df, test_df, official_test_rul) for FD001."""
    folder = ensure_data()
    train = _read_table(folder / "train_FD001.txt")
    test = _read_table(folder / "test_FD001.txt")
    rul = np.loadtxt(folder / "RUL_FD001.txt").astype(np.float32)
    train["max_cycle"] = train.groupby("engine_id")["cycle"].transform("max")
    train["RUL_uncapped"] = train["max_cycle"] - train["cycle"]
    return train, test, rul


def _all_windows(df, feats):
    """Every 30-cycle window of every engine. Returns X, uncapped RUL, engine id."""
    xs, ys, gs = [], [], []
    for eid, g in df.groupby("engine_id", sort=True):
        g = g.sort_values("cycle")
        x = g[feats].to_numpy(np.float32)
        y = g["RUL_uncapped"].to_numpy(np.float32)
        for end in range(WINDOW - 1, len(g)):
            xs.append(x[end - WINDOW + 1:end + 1])
            ys.append(y[end])
            gs.append(eid)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(gs)


def _truncated_windows(df, feats, n_cuts=CUTS_PER_ENGINE, seed=SELECTION_SEED):
    """Fixed, test-like selection windows.

    For each validation engine, the admissible cut points (RUL in SELECTION_RUL_RANGE)
    are split into n_cuts equal strata and one cut is drawn per stratum, so the
    selection set covers the full RUL range. The label is the UNCAPPED RUL at the cut.
    """
    rng = np.random.default_rng(seed)
    lo, hi = SELECTION_RUL_RANGE
    xs, ys, gs = [], [], []
    for eid, g in df.groupby("engine_id", sort=True):
        g = g.sort_values("cycle").reset_index(drop=True)
        ok = g.index[(g.index >= WINDOW - 1) & (g["RUL_uncapped"] >= lo)
                     & (g["RUL_uncapped"] <= hi)].to_numpy()
        for stratum in np.array_split(ok, min(n_cuts, len(ok))):
            end = int(rng.choice(stratum))
            xs.append(g.loc[end - WINDOW + 1:end, feats].to_numpy(np.float32))
            ys.append(g.loc[end, "RUL_uncapped"])
            gs.append(eid)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), np.asarray(gs)


def _test_windows(test_df, feats, rul):
    """Last window of each official test engine, left-padded with its first row."""
    xs, gs = [], []
    for eid, g in test_df.groupby("engine_id", sort=True):
        x = g.sort_values("cycle")[feats].to_numpy(np.float32)
        if len(x) < WINDOW:
            x = np.vstack([np.repeat(x[:1], WINDOW - len(x), axis=0), x])
        xs.append(x[-WINDOW:])
        gs.append(eid)
    return np.asarray(xs, np.float32), np.asarray(rul, np.float32), np.asarray(gs)


@lru_cache(maxsize=1)
def prepare_data():
    """Run the full, leakage-free preprocessing pipeline once and return a namespace."""
    train_raw, test_raw, rul_test = load_fd001()

    engine_ids = train_raw["engine_id"].unique()
    train_ids, val_ids = train_test_split(engine_ids, test_size=0.20,
                                          random_state=SPLIT_SEED)
    assert not set(train_ids) & set(val_ids), "engine leakage between partitions"
    train_df = train_raw[train_raw.engine_id.isin(train_ids)].copy()
    val_df = train_raw[train_raw.engine_id.isin(val_ids)].copy()
    test_df = test_raw.copy()

    all_features = COLUMNS[2:]
    scaler = StandardScaler().fit(train_df[all_features])      # training engines only
    for df in (train_df, val_df, test_df):
        df[all_features] = scaler.transform(df[all_features])

    spread = train_df[all_features].std()
    features = spread[spread > 1e-8].index.tolist()            # drops constant channels
    sensors = [f for f in features if f.startswith("sensor_")]
    feature_index = {"all": list(range(len(features))),
                     "sensors": [features.index(f) for f in sensors]}

    X_train, y_train, g_train = _all_windows(train_df, features)
    X_stop, y_stop, g_stop = _all_windows(val_df, features)
    X_select, y_select, g_select = _truncated_windows(val_df, features)
    X_test, y_test, g_test = _test_windows(test_df, features, rul_test)

    return SimpleNamespace(
        train_raw=train_raw, test_raw=test_raw, train_df=train_df, val_df=val_df,
        test_df=test_df, scaler=scaler, all_features=all_features,
        constant_features=spread[spread <= 1e-8].index.tolist(), features=features,
        sensor_features=sensors, feature_index=feature_index,
        train_ids=np.sort(train_ids), val_ids=np.sort(val_ids),
        X_train=X_train, y_train=y_train, g_train=g_train,
        X_stop=X_stop, y_stop=y_stop, g_stop=g_stop,
        X_select=X_select, y_select=y_select, g_select=g_select,
        X_test=X_test, y_test=y_test, g_test=g_test)


def subset(X, feature_set):
    """Select the input channels of a feature set ('all' = 17, 'sensors' = 15)."""
    return np.ascontiguousarray(X[:, :, prepare_data().feature_index[feature_set]])


# --------------------------------------------------------------------------- #
# 3. Network
# --------------------------------------------------------------------------- #
class RULModel(nn.Module):
    """One configurable family of compact RUL networks.

    architecture : 'cnn' (conv only), 'lstm' (recurrent only) or 'cnn_lstm'
    pool         : 'last' (final time step), 'mean' (average over time) or
                   'attention' (learned temporal weights)
    Attention parameters are created only when pool == 'attention', so parameter
    counts are honest across the pooling variants.
    """

    def __init__(self, input_features, architecture, pool="last", conv_layers=1,
                 filters=32, hidden=32):
        super().__init__()
        assert architecture in {"cnn", "lstm", "cnn_lstm"}
        assert pool in {"last", "mean", "attention"}
        self.architecture, self.pool = architecture, pool
        channels = input_features
        if architecture != "lstm":
            assert conv_layers >= 1 or architecture == "cnn_lstm"
            layers = []
            for _ in range(conv_layers):
                layers += [nn.Conv1d(channels, filters, 3, padding=1), nn.ReLU()]
                channels = filters
            self.cnn = nn.Sequential(*layers)
        if architecture != "cnn":
            self.lstm = nn.LSTM(channels, hidden, batch_first=True)
            channels = hidden
        if architecture == "lstm":
            channels = hidden
        size = channels
        if pool == "attention":
            self.attention_hidden = nn.Linear(size, size)
            self.attention_score = nn.Linear(size, 1, bias=False)
        self.head = nn.Linear(size, 1)

    def forward(self, x, uniform_attention=False, mask_step=None,
                return_representations=False):
        """x: (batch, time, features).

        uniform_attention : replace learned attention weights by 1/T (inference test)
        mask_step         : remove one time step from the attention softmax
        """
        conv = None
        sequence = x
        if self.architecture != "lstm":
            conv = self.cnn(x.transpose(1, 2)).transpose(1, 2)
            sequence = conv
        if self.architecture != "cnn":
            sequence = self.lstm(sequence)[0]

        weights = None
        if self.pool == "last":
            context = sequence[:, -1]
        elif self.pool == "mean":
            context = sequence.mean(dim=1)
        else:
            scores = self.attention_score(torch.tanh(self.attention_hidden(sequence)))
            if mask_step is not None:
                scores = scores.clone()
                scores[:, mask_step] = -1e9
            if uniform_attention:
                weights = torch.full_like(scores, 1.0 / sequence.shape[1])
            else:
                weights = torch.softmax(scores, dim=1)
            context = (weights * sequence).sum(dim=1)

        prediction = self.head(context).squeeze(-1)
        if return_representations:
            return prediction, {"conv": conv, "sequence": sequence,
                                "context": context, "attention": weights}
        return prediction


CORE_SPECS = {
    "CNN-only":           dict(architecture="cnn",      pool="mean",      conv_layers=1, features="all"),
    "LSTM-last":          dict(architecture="lstm",     pool="last",      conv_layers=0, features="all"),
    "CNN-LSTM-last":      dict(architecture="cnn_lstm", pool="last",      conv_layers=1, features="all"),
    "CNN-LSTM-mean":      dict(architecture="cnn_lstm", pool="mean",      conv_layers=1, features="all"),
    "CNN-LSTM-attention": dict(architecture="cnn_lstm", pool="attention", conv_layers=1, features="all"),
}
EXTRA_SPECS_FILE = OUT / "extra_specs.json"


def register_specs(specs):
    """Persist additional (ablation) specs so later notebooks can rebuild them."""
    current = load_json(EXTRA_SPECS_FILE) if EXTRA_SPECS_FILE.exists() else {}
    current.update(specs)
    save_json(current, EXTRA_SPECS_FILE)


def all_specs():
    extra = load_json(EXTRA_SPECS_FILE) if EXTRA_SPECS_FILE.exists() else {}
    return {**CORE_SPECS, **extra}


def build_model(spec):
    kwargs = {k: v for k, v in spec.items() if k != "features"}
    n_inputs = len(prepare_data().feature_index[spec["features"]])
    return RULModel(input_features=n_inputs, **kwargs).to(DEVICE)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# 4. Training (with a run cache so a dropped session can simply be re-run)
# --------------------------------------------------------------------------- #
def _batches(X, y, generator=None):
    n = len(X)
    order = torch.randperm(n, generator=generator) if generator is not None \
        else torch.arange(n)
    for start in range(0, n, BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        yield X[idx], y[idx]


def _safe(name):
    return name.replace("+", "_plus_").replace(" ", "_")


def _run_paths(name, cap, seed):
    key = f"{_safe(name)}_cap{cap}_seed{seed}"
    return CKPT / f"{key}.pt", RUNS / f"{key}.json"


def fit_model(spec, cap, seed):
    """Train one model; returns (model, info). Early stopping on all validation windows."""
    D = prepare_data()
    set_seed(seed)
    model = build_model(spec)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    Xtr = torch.tensor(subset(D.X_train, spec["features"]), device=DEVICE)
    ytr = torch.tensor(np.minimum(D.y_train, cap) / cap, device=DEVICE)
    Xst = torch.tensor(subset(D.X_stop, spec["features"]), device=DEVICE)
    yst = torch.tensor(np.minimum(D.y_stop, cap) / cap, device=DEVICE)

    generator = torch.Generator().manual_seed(seed)       # created once -> order varies per epoch
    best, best_state, stale, stopped, history, train_history = float("inf"), None, 0, False, [], []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running = 0.0
        for xb, yb in _batches(Xtr, ytr, generator):
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(yb)
        train_history.append(running / len(ytr))

        model.eval()
        with torch.no_grad():
            total = sum(criterion(model(xb), yb).item() * len(yb) for xb, yb in _batches(Xst, yst))
        value = total / len(yst)
        history.append(value)
        if value < best:
            best, best_state, stale = value, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= PATIENCE:
            stopped = True
            break

    model.load_state_dict(best_state)
    model.eval()
    info = {"epochs_completed": epoch, "early_stopped": stopped, "best_scaled_mse": best,
            "parameters": count_parameters(model), "history": history,
            "train_history": train_history, "cap": cap, "seed": seed}
    return model, info


def train_or_load(name, cap, seed, verbose=True):
    """Load a cached run, or train it and cache the checkpoint plus its log."""
    spec = all_specs()[name]
    ckpt, info_path = _run_paths(name, cap, seed)
    if ckpt.exists() and info_path.exists():
        model = build_model(spec)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        model.eval()
        return model, load_json(info_path)

    started = time.time()
    model, info = fit_model(spec, cap, seed)
    torch.save(model.state_dict(), ckpt)
    # verify the reload round-trip reproduces the in-memory predictions
    check = build_model(spec)
    check.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    check.eval()
    probe = torch.tensor(subset(prepare_data().X_select[:32], spec["features"]), device=DEVICE)
    with torch.inference_mode():
        assert torch.allclose(model(probe), check(probe), atol=1e-6), "reload mismatch"
    info["train_seconds"] = round(time.time() - started, 1)
    save_json(info, info_path)
    if verbose:
        print(f"trained {name:<28s} cap={cap:<3d} seed={seed:<5d} epochs={info['epochs_completed']:<3d} "
              f"early_stop={info['early_stopped']!s:<5} params={info['parameters']:<6d} "
              f"{info['train_seconds']}s")
    return model, info


_MODEL_CACHE = {}


def get_model(name, cap, seed):
    key = (name, cap, seed)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = train_or_load(name, cap, seed, verbose=False)[0]
    return _MODEL_CACHE[key]


def load_run_info(name, cap, seed):
    return load_json(_run_paths(name, cap, seed)[1])


# --------------------------------------------------------------------------- #
# 5. Prediction, metrics, baselines, statistics
# --------------------------------------------------------------------------- #
def predict_cycles(model, X, spec, cap, **forward_kwargs):
    """Predict RUL in cycles for windows X (all 17 channels; subset applied here)."""
    Xt = torch.tensor(subset(X, spec["features"]), device=DEVICE)
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(Xt), 512):
            out.append(model(Xt[start:start + 512], **forward_kwargs).cpu().numpy())
    return np.concatenate(out) * cap


def metrics(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


def phm_score(y, p):
    """Asymmetric PHM08 score (late predictions are penalised more). Lower is better."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def run_models(specs, caps, seeds=None, verbose=True):
    """Train (or load) every spec x cap x seed; score on the fixed selection set."""
    D = prepare_data()
    seeds = seeds or SEEDS
    rows = []
    register_specs({n: s for n, s in specs.items() if n not in CORE_SPECS})
    for name in specs:
        for cap in caps:
            for seed in seeds:
                model, info = train_or_load(name, cap, seed, verbose=verbose)
                pred = predict_cycles(model, D.X_select, specs[name], cap)
                late = D.y_select <= 30
                row = {"model": name, "cap": cap, "seed": seed,
                       "params": info["parameters"], "epochs": info["epochs_completed"],
                       "early_stopped": info["early_stopped"],
                       "best_scaled_mse": info["best_scaled_mse"]}
                m = metrics(D.y_select, pred)
                row.update({f"val_{k}": v for k, v in m.items()})
                row["val_RMSE_late"] = float(np.sqrt(np.mean((pred[late] - D.y_select[late]) ** 2)))
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, metric="val_RMSE"):
    """Mean +/- SD (sample SD over seeds) per model and cap."""
    g = df.groupby(["model", "cap"], sort=False)
    out = g.agg(params=("params", "first"), rmse_mean=(metric, "mean"),
                rmse_sd=(metric, "std"), mae_mean=("val_MAE", "mean"),
                late_rmse_mean=("val_RMSE_late", "mean"), epochs_mean=("epochs", "mean"),
                early_stopped=("early_stopped", "sum"), n_seeds=("seed", "count"))
    out["rmse_sd"] = out["rmse_sd"].fillna(0.0)
    return out.reset_index()


def parsimonious_choice(summary):
    """Fewest parameters within one seed-SD of the best mean RMSE."""
    best = summary.loc[summary["rmse_mean"].idxmin()]
    tolerance = float(best["rmse_sd"])
    eligible = summary[summary["rmse_mean"] <= best["rmse_mean"] + tolerance]
    chosen = eligible.loc[eligible["params"].idxmin()]
    return chosen["model"], best["model"], tolerance


def val_predictions(name, cap, seeds=None, **forward_kwargs):
    """Predictions on the selection set, shape (n_seeds, n_windows)."""
    D = prepare_data()
    spec = all_specs()[name]
    return np.stack([predict_cycles(get_model(name, cap, s), D.X_select, spec, cap,
                                    **forward_kwargs) for s in (seeds or SEEDS)])


def ridge_baseline(cap, alphas=(0.1, 1, 10, 100, 1e3, 1e4, 1e5)):
    """Ridge on flattened windows. Alpha is chosen on the early-stopping windows."""
    D = prepare_data()
    Xtr = D.X_train.reshape(len(D.X_train), -1)
    ytr = np.minimum(D.y_train, cap)
    Xst = D.X_stop.reshape(len(D.X_stop), -1)
    yst = np.minimum(D.y_stop, cap)
    table = []
    for a in alphas:
        m = Ridge(alpha=a, solver="lsqr", tol=1e-3, max_iter=1000).fit(Xtr, ytr)
        table.append((a, float(np.sqrt(np.mean((m.predict(Xst) - yst) ** 2)))))
    best_alpha = min(table, key=lambda t: t[1])[0]
    model = Ridge(
        alpha=best_alpha,
        solver="lsqr",
        tol=1e-3,
        max_iter=1000,
    ).fit(Xtr, ytr)
    return model, best_alpha, pd.DataFrame(table, columns=["alpha", "stop_RMSE"])


def ridge_predict(model, X):
    return model.predict(X.reshape(len(X), -1))


def paired_cluster_bootstrap(y, pred_a, pred_b, groups, n_boot=5000, seed=0):
    """Paired bootstrap of RMSE(a) - RMSE(b), resampling whole engines.

    pred_a / pred_b: (n,) or (n_seeds, n). Squared errors are averaged over seeds
    per window first, so the same engines and windows are compared for both models.
    Negative delta means model a has the lower error.
    """
    y = np.asarray(y)
    se_a = np.mean((np.atleast_2d(pred_a) - y) ** 2, axis=0)
    se_b = np.mean((np.atleast_2d(pred_b) - y) ** 2, axis=0)
    labels, inverse = np.unique(groups, return_inverse=True)
    k = len(labels)
    count = np.bincount(inverse, minlength=k).astype(float)
    sum_a = np.bincount(inverse, weights=se_a, minlength=k)
    sum_b = np.bincount(inverse, weights=se_b, minlength=k)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    n = count[draws].sum(axis=1)
    delta = np.sqrt(sum_a[draws].sum(axis=1) / n) - np.sqrt(sum_b[draws].sum(axis=1) / n)
    point = float(np.sqrt(se_a.mean()) - np.sqrt(se_b.mean()))
    return {"rmse_a": float(np.sqrt(se_a.mean())), "rmse_b": float(np.sqrt(se_b.mean())),
            "delta_rmse": point, "ci_low": float(np.percentile(delta, 2.5)),
            "ci_high": float(np.percentile(delta, 97.5)),
            "prob_a_better": float((delta < 0).mean()), "n_engines": int(k)}


def bootstrap_rmse_ci(y, pred, groups, n_boot=5000, seed=0):
    """Engine-cluster bootstrap 95% CI for one model's RMSE."""
    y = np.asarray(y)
    se = np.mean((np.atleast_2d(pred) - y) ** 2, axis=0)
    labels, inverse = np.unique(groups, return_inverse=True)
    k = len(labels)
    count = np.bincount(inverse, minlength=k).astype(float)
    total = np.bincount(inverse, weights=se, minlength=k)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    boot = np.sqrt(total[draws].sum(axis=1) / count[draws].sum(axis=1))
    return float(np.sqrt(se.mean())), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def bin_table(y, preds_by_model, edges=RUL_BINS):
    """Per-RUL-bin MAE and mean residual (pred - true), averaged over seeds."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y >= lo) & (y < hi) if hi != edges[-1] else (y >= lo) & (y <= hi)
        for name, p in preds_by_model.items():
            p = np.atleast_2d(p)
            rows.append({"RUL bin": f"{lo}-{hi}", "n": int(mask.sum()), "model": name,
                         "MAE": float(np.mean([np.abs(q[mask] - y[mask]).mean() for q in p])),
                         "mean residual": float(np.mean([(q[mask] - y[mask]).mean() for q in p]))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 6. Representations and probes
# --------------------------------------------------------------------------- #
def extract_representations(model, X, spec):
    """Frozen-network representations for windows X.

    conv_mean  : convolution output averaged over time (None for LSTM-only)
    lstm_final : recurrent output at the last time step
    context    : the vector fed to the output layer
    attention  : (n, T) attention weights (None unless pool == 'attention')
    """
    Xt = torch.tensor(subset(X, spec["features"]), device=DEVICE)
    model.eval()
    parts = {"conv_mean": [], "lstm_final": [], "context": [], "attention": []}
    # Small CPU batches avoid pathological LSTM/OpenMP slowdowns observed on
    # some notebook runtimes; representations are inference-only, so this has
    # no effect on model outputs or metrics.
    representation_batch_size = 16
    with torch.inference_mode():
        for start in range(0, len(Xt), representation_batch_size):
            _, rep = model(Xt[start:start + representation_batch_size], return_representations=True)
            if rep["conv"] is not None:
                parts["conv_mean"].append(rep["conv"].mean(dim=1).cpu().numpy())
            parts["lstm_final"].append(rep["sequence"][:, -1].cpu().numpy())
            parts["context"].append(rep["context"].cpu().numpy())
            if rep["attention"] is not None:
                parts["attention"].append(rep["attention"].squeeze(-1).cpu().numpy())
    return {k: (np.concatenate(v) if v else None) for k, v in parts.items()}


def fit_probe(Z_train, y_train_cycles, Z_eval):
    """Frozen linear probe: standardise + RidgeCV on training-engine windows."""
    scaler = StandardScaler().fit(Z_train)
    probe = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(scaler.transform(Z_train), y_train_cycles)
    return probe.predict(scaler.transform(Z_eval)), float(probe.alpha_)
