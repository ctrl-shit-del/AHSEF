"""AHSEF review-round experiments: shared code for the revision notebook.

Runs inside a checkout of the AHSEF repository (with the benchmark patch applied),
from the repository root. Nothing here reads a test split unless a function is
called with split="test", and the notebook only does that after the second
design record (FREEZE2.json) has been written and its checksums verified.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from cp3_benchmark import PLAN  # noqa: E402  dataset -> (experiment, masked, control, protocol, pairs)
from post_cascade_knn import STANDALONE, cascade_pair  # noqa: E402
from src.hsen.routing import (  # noqa: E402
    Pair, _buy_mask, apply_routers, build_pair, evaluate, fit_routers, ranking_quality, router_scores,
)

ROOT = Path("results/hsen")
IST = timezone(timedelta(hours=5, minutes=30))
INFORMATIVE = {("cremad", "video", "audio+video"), ("cremad", "audio", "audio+video"),
               ("iemocap", "text", "audio+text"), ("iemocap", "audio", "audio+text"),
               ("meld", "text", "audio+video+text"), ("meld", "text", "audio+text")}
BUDGET = 0.25


def now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ===================================================================== training
CANON = ("audio", "video", "text")


def train_args(template: pd.Series, seed: int, run_name: str) -> list[str]:
    """CLI flags for scripts/train_hsen_cuda.py rebuilt from a recorded run (seed 42) with a new seed.

    The template rows come from evidence/run_configs_and_validation_metrics.csv of the
    reproducibility package, i.e. each original run's own recorded configuration.
    """
    t = template
    exp = t["trainer.experiment"]
    mods = "+".join(m for m in CANON if m in json.loads(t["model.modalities"]))
    a = ["--dataset", exp, "--modalities", mods, "--seed", str(seed), "--run_name", run_name,
         "--epochs", str(int(t["trainer.epochs"])), "--lr", str(t["trainer.learning_rate"]),
         "--weight_decay", str(t["trainer.weight_decay"]), "--optimizer", t["trainer.optimizer"],
         "--scheduler", t["trainer.scheduler"], "--warmup_ratio", str(t["trainer.warmup_ratio"]),
         "--gradient_clip", str(t["trainer.gradient_clip"]), "--patience", str(int(t["trainer.patience"])),
         "--min_epochs", str(int(t["trainer.min_epochs"])), "--batch_size", str(int(t["trainer.batch_size"])),
         "--eval_batch_size", str(int(t["trainer.eval_batch_size"])),
         "--modality_dropout", str(t["trainer.modality_dropout"]),
         "--fusion", t["model.fusion"], "--model_dim", str(int(t["model.model_dim"])),
         "--num_layers", str(int(t["model.num_layers"])), "--num_heads", str(int(t["model.num_heads"])),
         "--dropout", str(t["model.dropout"]), "--attention_dropout", str(t["model.attention_dropout"]),
         "--focal_gamma", str(t["loss.focal_gamma"]), "--class_weights", str(t["loss.class_weights"]),
         "--lambda_cls", str(t["loss.lambda_cls"]), "--lambda_valence", str(t["loss.lambda_valence"]),
         "--lambda_arousal", str(t["loss.lambda_arousal"]), "--head", t["loss.classification_loss"],
         "--lambda_kl", str(t["loss.lambda_kl"]), "--kl_anneal_epochs", str(int(t["loss.kl_anneal_epochs"])),
         "--regression_loss", t["loss.regression_loss"], "--label_smoothing", str(t["loss.label_smoothing"])]
    sel = t.get("trainer.select_metric")
    if isinstance(sel, str) and sel.strip():
        a += ["--select_metric", sel]
    std = t.get("trainer.standardize")
    if isinstance(std, str) and std.strip() not in ("", "[]"):
        a += ["--standardize", ",".join(json.loads(std))]
    fdir = t.get("trainer.feature_dir")
    if isinstance(fdir, str) and fdir.strip():
        a += ["--feature_dir", fdir]
    return a


def run_families(dataset: str) -> list[str]:
    """Every run-name pattern a seed needs: masked joint, unmasked joint, standalone anchor models."""
    exp, masked, control, protocol, pairs = PLAN[dataset]
    stand = sorted({STANDALONE[(dataset, a)] for a, _ in pairs})
    return [masked, control] + stand


def run_dir(dataset: str, pattern: str, seed: int) -> Path:
    return ROOT / PLAN[dataset][0] / pattern.format(seed)


def finished(path: Path) -> bool:
    return (path / "run_summary.json").exists() and any(path.rglob("best*.pt"))


def export(path: Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(path / f"subset_predictions_{split}.parquet")


# ===================================================================== anchor-only gate (DynMM-style)
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def gate_inputs(frame: pd.DataFrame, pair: Pair, anchor_vecs: pd.DataFrame | None):
    """Anchor-side inputs (embedding + anchor class probabilities) and the two cross-entropies."""
    ids = pair.table["sample_id"].to_numpy()
    a = frame[frame.subset == pair.anchor].set_index("sample_id").loc[ids]
    t = frame[frame.subset == pair.target].set_index("sample_id").loc[ids]
    cols = sorted((c for c in a.columns if c.startswith("logit_")), key=lambda c: int(c.split("_")[1]))
    pa, pt = softmax(a[cols].to_numpy(float)), softmax(t[cols].to_numpy(float))
    y = a["true_id"].to_numpy(int)
    ce_a = -np.log(np.clip(pa[np.arange(len(y)), y], 1e-8, 1))
    ce_t = -np.log(np.clip(pt[np.arange(len(y)), y], 1e-8, 1))
    avail = pair.table["available"].to_numpy()
    ce_t = np.where(avail, ce_t, ce_a)          # an unavailable candidate cannot change anything
    parts = [pa]
    if anchor_vecs is not None:
        parts.insert(0, anchor_vecs.loc[ids].to_numpy(float))
    return np.hstack(parts).astype(np.float32), ce_a.astype(np.float32), ce_t.astype(np.float32)


def _fit_gate(X, ce_a, ce_t, lam, seed, epochs=300):
    import torch
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt = torch.tensor((X - mu) / sd); a = torch.tensor(ce_a); t = torch.tensor(ce_t)
    for _ in range(epochs):
        g = torch.sigmoid(net(Xt)).squeeze(1)
        loss = (g * t + (1 - g) * a + lam * g).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return {"net": net, "mu": mu, "sd": sd, "lam": lam}


def gate_score(model, X):
    import torch
    with torch.no_grad():
        return torch.sigmoid(model["net"](torch.tensor((X - model["mu"]) / model["sd"]))).squeeze(1).numpy()


def fit_gate(X, ce_a, ce_t, seed, budget=BUDGET):
    """Choose the cost penalty so that the mean gate on the fitting data matches the budget."""
    lo, hi = -5.0, 5.0
    best, best_gap = None, float("inf")
    for _ in range(16):
        lam = (lo + hi) / 2
        m = _fit_gate(X, ce_a, ce_t, lam, seed)
        mean_g = float(gate_score(m, X).mean())
        if abs(mean_g - budget) < best_gap:
            best, best_gap = m, abs(mean_g - budget)
        if mean_g > budget:
            lo = lam
        else:
            hi = lam
    assert best_gap < 0.03, f"gate missed the budget by {best_gap:.3f} (lam={best['lam']:.3f})"
    return best


def gate_oof(X, ce_a, ce_t, table, seed, folds=5):
    from sklearn.model_selection import StratifiedGroupKFold
    gain = (table["target_correct"] - table["anchor_correct"]).to_numpy()
    out = np.full(len(X), np.nan)
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, (gain > 0).astype(int),
                                                                                         table["group"]):
        out[te] = gate_score(fit_gate(X[tr], ce_a[tr], ce_t[tr], seed), X[te])
    return out


# ===================================================================== generative imputer (CAMA-style, CREMA-D)
def pooled_vectors(run: Path, split: str):
    """Per-modality pooled vectors inside the fusion model, plus labels and anchor probs, for one split."""
    import torch
    from src.hsen.data import collate_hsen
    from src.hsen.experiment import build_experiment, run_feature_root
    from src.hsen.export_subsets import load_run, restore_model
    summary = load_run(run)
    trainer, mc = summary["trainer_config"], summary["model_config"]
    mods = tuple(mc["modalities"])
    bundle = build_experiment(experiment=trainer["experiment"], modalities=mods, fusion=mc.get("fusion", "concat"),
                              model_overrides={k: mc[k] for k in ("model_dim", "num_layers", "num_heads",
                                               "ffn_multiplier", "conv_kernel", "dropout", "attention_dropout",
                                               "modality_heads", "predict_valence", "predict_arousal",
                                               "max_length") if k in mc},
                              include_test=(split == "test"), feature_root=run_feature_root(summary),
                              standardize=tuple(trainer.get("standardize") or ()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = restore_model(run, summary, bundle, device)
    model.eval()
    ds = bundle.datasets[split]
    dims = {m: int(ds.feature_dims[m]) for m in mods}
    ids, vecs, avail = [], {m: [] for m in mods}, {m: [] for m in mods}
    for start in range(0, len(ds), 128):
        samples = [ds[i] for i in range(start, min(start + 128, len(ds)))]
        batch = collate_hsen(samples, modalities=mods, feature_dims=dims)
        with torch.no_grad():
            out = model({k: v.to(device) for k, v in batch["features"].items()},
                        {k: v.to(device) for k, v in batch["masks"].items()},
                        {k: v.to(device) for k, v in batch["available"].items()})
        for m in mods:
            vecs[m].append(out["modality_vectors"][m].float().cpu().numpy())
            avail[m].append(batch["available"][m].cpu().numpy())
        ids += [str(s.sample_id) for s in samples]
    return model, mods, ids, {m: np.concatenate(v) for m, v in vecs.items()}, {m: np.concatenate(v).astype(bool)
                                                                            for m, v in avail.items()}


class CVAE:
    """Conditional VAE on pooled vectors: generates the candidate's vector from the anchor's."""

    def __init__(self, d_a, d_c, z=32, h=256, beta=1.0, seed=0):
        import torch
        torch.manual_seed(seed)
        nn = torch.nn
        self.enc = nn.Sequential(nn.Linear(d_a + d_c, h), nn.GELU(), nn.Linear(h, 2 * z))
        self.dec = nn.Sequential(nn.Linear(d_a + z, h), nn.GELU(), nn.Linear(h, d_c))
        self.z, self.beta = z, beta

    def fit(self, A, C, epochs=200, lr=1e-3, batch=256, device="cpu"):
        import torch
        self.enc.to(device); self.dec.to(device)
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.dec.parameters()), lr=lr)
        A, C = torch.tensor(A, device=device), torch.tensor(C, device=device)
        for _ in range(epochs):
            perm = torch.randperm(len(A), device=device)
            for i in range(0, len(A), batch):
                ix = perm[i:i + batch]
                mu, logv = self.enc(torch.cat([A[ix], C[ix]], 1)).chunk(2, 1)
                zz = mu + torch.randn_like(mu) * (0.5 * logv).exp()
                rec = self.dec(torch.cat([A[ix], zz], 1))
                kl = -0.5 * (1 + logv - mu ** 2 - logv.exp()).sum(1).mean()
                loss = ((rec - C[ix]) ** 2).sum(1).mean() + self.beta * kl
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    def sample(self, A, k, device="cpu"):
        import torch
        with torch.no_grad():
            A = torch.tensor(A, device=device).repeat_interleave(k, 0)
            zz = torch.randn(len(A), self.z, device=device)
            return self.dec(torch.cat([A, zz], 1))


def generative_scores(model, mods, anchor, target, vecs, avail, cvae, k=100, device="cpu"):
    """Mean KL(p_anchor || p_imputed) over k generated candidate vectors (ConcatFusion models)."""
    import torch
    am = tuple(anchor.split("+")); cm = tuple(m for m in target.split("+") if m not in am)
    assert len(cm) == 1, "one candidate modality"
    c = cm[0]
    fusion = model.fusion

    def head(vectors: dict, flags: dict):
        # ConcatFusion always concatenates every configured modality; an absent one enters as a zero
        # vector with its availability flag at zero, exactly as in the model's own forward pass.
        n_rows = len(next(iter(vectors.values())))
        dim = next(iter(vectors.values())).shape[1]
        vs, fs = [], []
        for m in fusion.modalities:
            if m in vectors:
                vs.append(vectors[m]); fs.append(flags[m])
            else:
                vs.append(torch.zeros(n_rows, dim, device=device)); fs.append(torch.zeros(n_rows, device=device))
        x = torch.cat(vs + [torch.stack(fs, 1)], -1)
        return torch.softmax(model.emotion_head(fusion.output_norm(fusion.project(x))).float(), -1)

    n = len(next(iter(vecs.values())))
    A = np.hstack([vecs[m] for m in am]).astype(np.float32)
    out = np.zeros(n)
    with torch.no_grad():
        for start in range(0, n, 64):
            sl = slice(start, min(start + 64, n)); b = sl.stop - sl.start
            va = {m: torch.tensor(vecs[m][sl], device=device) for m in am}
            ones = torch.ones(b, device=device)
            p_a = head(va, {m: ones for m in am})                                     # anchor only
            gen = cvae.sample(A[sl], k, device)                                       # [b*k, d]
            vk = {m: va[m].repeat_interleave(k, 0) for m in am} | {c: gen}
            p_i = head(vk, {m: torch.ones(b * k, device=device) for m in am + (c,)})
            p_a_k = p_a.repeat_interleave(k, 0)
            kl = (p_a_k * (torch.log(p_a_k + 1e-8) - torch.log(p_i + 1e-8))).sum(1)
            out[sl] = kl.view(b, k).mean(1).cpu().numpy()
    return out


# ===================================================================== pooled paired bootstrap
def cluster_of(dataset: str, table: pd.DataFrame) -> np.ndarray:
    if dataset == "cremad":
        return table["sample_id"].str.split("_").str[1].to_numpy()
    return table["group"].to_numpy()


def routed(table: pd.DataFrame, score: np.ndarray, seed: int) -> np.ndarray:
    mask = _buy_mask(score, table["available"].to_numpy(), BUDGET, np.random.default_rng(seed + 1))
    return np.where(mask, table["target_correct"], table["anchor_correct"]).astype(float)


def pooled_difference(units: list[dict], resamples=1000, seed=12345):
    """units: dicts with dataset, pair (key), table, a and b (routed correctness of two systems).

    As in the paper's pooled intervals: for every pair, clusters are drawn once per resample and shared
    by that pair's seeds; the difference A - B is averaged over all (pair, seed) units.
    """
    rng = np.random.default_rng(seed)
    point = np.mean([u["a"].mean() - u["b"].mean() for u in units]) * 100
    members = []
    for u in units:
        cl = cluster_of(u["dataset"], u["table"])
        members.append({g: np.flatnonzero(cl == g) for g in np.unique(cl)})
    pairs = sorted({u["pair"] for u in units})
    labels = {p: sorted(set.intersection(*(set(m) for u, m in zip(units, members) if u["pair"] == p)))
              for p in pairs}
    boots = []
    for _ in range(resamples):
        pick = {p: [labels[p][i] for i in rng.integers(0, len(labels[p]), len(labels[p]))] for p in pairs}
        vals = []
        for u, m in zip(units, members):
            ix = np.concatenate([m[g] for g in pick[u["pair"]]])
            vals.append(u["a"][ix].mean() - u["b"][ix].mean())
        boots.append(np.mean(vals) * 100)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def pooled_advantage(units: list[dict], resamples=1000, draws=200, seed=0):
    """Pooled 95% interval of a router's advantage over random: units are dicts with dataset, pair, table, score, seed."""
    rng = np.random.default_rng(seed)
    point = np.mean([float(evaluate(Pair("a", "a+b", u["table"]), {"r": u["score"]}, budgets=(BUDGET,),
                                    seed=u["seed"])["advantage"].iloc[0]) for u in units]) * 100
    members = []
    for u in units:
        cl = cluster_of(u["dataset"], u["table"])
        members.append({g: np.flatnonzero(cl == g) for g in np.unique(cl)})
    pairs = sorted({u["pair"] for u in units})
    labels = {p: sorted(set.intersection(*(set(m) for u, m in zip(units, members) if u["pair"] == p))) for p in pairs}
    boots = []
    for _ in range(resamples):
        pick = {p: [labels[p][i] for i in rng.integers(0, len(labels[p]), len(labels[p]))] for p in pairs}
        vals = []
        for u, m in zip(units, members):
            ix = np.concatenate([m[g] for g in pick[u["pair"]]])
            tb = u["table"].iloc[ix].reset_index(drop=True)
            vals.append(float(evaluate(Pair("a", "a+b", tb), {"r": u["score"][ix]}, budgets=(BUDGET,), draws=draws,
                                       seed=int(rng.integers(1 << 30)))["advantage"].iloc[0]))
        boots.append(np.mean(vals) * 100)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def align(t1: pd.DataFrame, t2: pd.DataFrame):
    """Row indices of the samples two pair tables share, in the same order."""
    common = pd.Index(t1["sample_id"]).intersection(pd.Index(t2["sample_id"]))
    i1 = pd.Index(t1["sample_id"]).get_indexer(common)
    i2 = pd.Index(t2["sample_id"]).get_indexer(common)
    return i1, i2
