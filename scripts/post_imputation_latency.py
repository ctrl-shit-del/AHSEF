"""Post-registration: the imputation router's own per-clip cost (validation only).

Times what the router adds once the anchor has been encoded: the kNN search
against the training pool plus k forward passes of the fusion model on
(own anchor, borrowed candidate). The training-pool index (pooled anchor
vectors and the candidate features) is built once and timed separately.
CPU with 8 threads, as in post_latency.py; MELD, masked seed 42, k = 10.
"""
import json, statistics as st, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hsen.experiment import build_experiment, run_feature_root  # noqa: E402
from src.hsen.export_subsets import load_run, restore_model  # noqa: E402
from src.hsen.imputation_acquisition import _forward, _pooled, _with  # noqa: E402

torch.set_num_threads(8)
RUN, K, N = Path("results/hsen/meld_emotion7/cp3_meld_mask30_seed42"), 10, 100
summary = load_run(RUN)
trainer, mc = summary["trainer_config"], summary["model_config"]
modalities = tuple(mc["modalities"])
bundle = build_experiment(
    experiment=trainer["experiment"], modalities=modalities, fusion=mc.get("fusion", "concat"),
    model_overrides={k: mc[k] for k in ("model_dim", "num_layers", "num_heads", "ffn_multiplier", "conv_kernel",
                                        "dropout", "attention_dropout", "modality_heads", "predict_valence",
                                        "predict_arousal", "max_length") if k in mc},
    include_test=False, feature_root=run_feature_root(summary), standardize=tuple(trainer.get("standardize") or ()))
device = torch.device("cpu")
model, _ = restore_model(RUN, summary, bundle, device)
model.eval()
pool, query = bundle.datasets["train"], bundle.datasets["validation"]
dims = {m: int(pool.feature_dims[m]) for m in modalities}
result = {"run": str(RUN), "k": K, "device": "cpu", "threads": 8}

for anchor, target in (("text", "audio+text"), ("text", "audio+video+text")):
    a_mods = tuple(anchor.split("+")); c_mods = tuple(m for m in target.split("+") if m not in a_mods)
    ok = lambda ds, i, ms: all(bool(ds._availability[m][i]) for m in ms)
    t0 = time.perf_counter()
    pool_idx = [i for i in range(len(pool)) if ok(pool, i, a_mods + c_mods)]
    pool_vecs = _pooled(pool, a_mods, pool_idx)
    pool_cand = [{m: pool[j].features[m] for m in c_mods} for j in pool_idx]
    build_s = time.perf_counter() - t0
    q_idx = [i for i in range(len(query)) if ok(query, i, a_mods)]
    q_idx = list(np.random.default_rng(0).choice(q_idx, N + 5, replace=False))
    times = []
    for n, qi in enumerate(q_idx):
        sample = query[qi]                                   # anchor features already paid for
        t = time.perf_counter()
        v = np.concatenate([f / max(np.linalg.norm(f), 1e-12)
                            for f in (sample.features[m].mean(0) for m in a_mods)]).astype(np.float32)
        nb = np.argpartition(-(pool_vecs @ v), K)[:K]
        probs = _forward(model, [_with(sample, a_mods, pool_cand[j]) for j in nb], modalities, dims, device)
        _ = (probs.argmax(1)).mean()
        if n >= 5:                                           # 5 warm-up clips
            times.append((time.perf_counter() - t) * 1000)
    result[f"{anchor}->{target}"] = {"median_ms": st.median(times), "p90_ms": float(np.percentile(times, 90)),
                                     "n": len(times), "pool_size": len(pool_idx), "index_build_s": build_s}
    print(anchor, target, result[f"{anchor}->{target}"], flush=True)

Path("results/hsen/post_imputation_latency.json").write_text(json.dumps(result, indent=1))
