"""CP2 / RQ2: evidential (Dirichlet) vs matched softmax as error detectors (validation only).

Error-detection AUROC per anchor and seed. Dirichlet measures (src/hsen/evidential.py):
vacuity u = K / S; composite = u + (1 - u) * dissonance (Josang dissonance), in [0, 1].
Output path: $OUT, default results/hsen/cp2_gate_table.csv.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, numpy as np, pandas as pd, pathlib, statistics as st
from src.hsen.training.metrics import _error_detection_auroc
anchors=[("iemocap","iemocap_erc6","text"),("iemocap","iemocap_erc6","audio"),("iemocap","iemocap_erc6","audio_text"),("meld","meld_emotion7","text"),("meld","meld_emotion7","audio_text")]
DIR=("vacuity","composite")
rows=[]
for ds,exp,mods in anchors:
    per=[]
    for s in (42,43,44):
        de=f"results/hsen/{exp}/cp2_{ds}_{mods}_evid_seed{s}"; dsft=f"results/hsen/{exp}/cp2_{ds}_{mods}_soft_seed{s}"
        for d in (de,dsft): assert not list(pathlib.Path(d).glob("*test*"))
        se=json.load(open(de+"/run_summary.json")); ss=json.load(open(dsft+"/run_summary.json"))
        assert se["loss_config"]["classification_loss"]=="evidential" and ss["loss_config"]["classification_loss"]=="focal"
        me=json.load(open(de+"/metrics/validation_metrics.json")); ms=json.load(open(dsft+"/metrics/validation_metrics.json")); ev=me["evidential"]
        p=pd.read_parquet(dsft+"/validation_predictions.parquet"); logit=p[[c for c in p.columns if c.startswith("logit_")]].to_numpy(float)
        prob=np.exp(logit-logit.max(1,keepdims=True)); prob/=prob.sum(1,keepdims=True); ok=p.true_id>=0
        correct=(prob.argmax(1)==p.true_id.to_numpy())[ok]
        soft_maxprob=_error_detection_auroc((1-prob.max(1))[ok],correct)
        soft_entropy=_error_detection_auroc((-(prob*np.log(prob+1e-12)).sum(1))[ok],correct)
        per.append(dict(seed=s,evid_wf1=me["weighted_f1"],soft_wf1=ms["weighted_f1"],evidence=ev["evidence_total_mean"],K=len(me["per_class"]),
            soft_best=max(soft_maxprob,soft_entropy),soft_maxprob=soft_maxprob,soft_entropy=soft_entropy,own_maxprob=ev["dirichlet_maxprob_auroc"],
            **{f"dir_{m}":ev[f"{m}_auroc"] for m in DIR}, evid_softmax_logits=ev["softmax_auroc"]))
    d=pd.DataFrame(per); best=max(DIR,key=lambda m:d[f"dir_{m}"].mean()); d["dir_best"]=d[f"dir_{best}"]
    vs_soft=d.dir_best-d.soft_best; vs_own=d.dir_best-d.own_maxprob
    g1=bool((d.evidence>d.K*0.5).all()); g2=bool((d.soft_wf1-d.evid_wf1).mean()<=0.02); g3=bool(vs_soft.mean()>=0.01 and vs_own.mean()>=0.01)
    print(f"\n### {ds} {mods.replace('_','+')}")
    print(f"  WF1 evid {d.evid_wf1.mean():.4f} vs matched softmax {d.soft_wf1.mean():.4f} (diff {(d.evid_wf1-d.soft_wf1).mean():+.4f})   | mean evidence {d.evidence.mean():.1f} (K={d.K[0]})")
    print(f"  error-detection AUROC: softmax arm maxprob {d.soft_maxprob.mean():.4f} entropy {d.soft_entropy.mean():.4f} | evid arm own max(a/S) {d.own_maxprob.mean():.4f} | vacuity {d.dir_vacuity.mean():.4f} composite {d.dir_composite.mean():.4f}")
    print(f"  best Dirichlet = {best}: vs matched softmax best {vs_soft.mean():+.4f} per-seed {[round(x,3) for x in vs_soft]} | vs own max(a/S) {vs_own.mean():+.4f} per-seed {[round(x,3) for x in vs_own]}")
    print(f"  GATE: evidence accumulates {'PASS' if g1 else 'FAIL'} | accuracy within 2pp {'PASS' if g2 else 'FAIL'} | H4 {'PASS' if g3 else 'FAIL'}")
    rows.append(d.assign(dataset=ds,anchor=mods,dir_measure=best))
pd.concat(rows).to_csv(os.environ.get("OUT", "results/hsen/cp2_gate_table.csv"),index=False); print("\nsaved results/hsen/cp2_gate_table.csv")
