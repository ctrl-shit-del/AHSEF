"""CREMA-D: do routers buy video where human raters needed the face? (RQ4, validation only)

face-needed  = the voice-only raters' modal vote (VoiceVote) misses the intended
               emotion AND the face-only raters' modal vote (FaceVote) matches it.
               The audio-visual vote (MultiModalVote) is computed but not used in
               this flag. A modal vote with ties lists several labels ("A:N");
               it counts as correct if the intended label is among them.
Votes come from CREMA-D's processedResults/summaryTable.csv. Output path:
$OUT, default results/hsen/cp3_cremad_human_perception.csv.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.paths import DATASETS_DIR  # noqa: E402
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from src.hsen.routing import build_pair, router_scores, _buy_mask
v=pd.read_csv(DATASETS_DIR / "CREMA-D/processedResults/summaryTable.csv")
code={"NEU":"N","HAP":"H","SAD":"S","ANG":"A","FEA":"F","DIS":"D"}
v["intended"]=v.FileName.str.split("_").str[2].map(code)
ok=lambda col: [str(i) in str(x).split(":") for i,x in zip(v.intended,v[col])]
v["voice_ok"]=ok("VoiceVote"); v["face_ok"]=ok("FaceVote"); v["mm_ok"]=ok("MultiModalVote")
v["needed_face"]=(~v.voice_ok)&v.face_ok
v["sample_id"]="CREMA-D_"+v.FileName
rows=[]
for arm,pat in (("masked","cp3_cremad_mask30_seed{}"),("unmasked","cremad_audio_video_base_seed{}")):
    for s in (42,43,44):
        x=pd.read_parquet(f"results/hsen/cremad_emotion6/{pat.format(s)}/subset_predictions_validation.parquet")
        p=build_pair(x,"audio","audio+video","classification"); sc=router_scores(p,seed=s)
        t=p.table.merge(v[["sample_id","voice_ok","face_ok","mm_ok","needed_face"]],on="sample_id",how="left")
        assert t.voice_ok.notna().all()
        base=dict(arm=arm,seed=s,n=len(t),human_voice_wrong=1-t.voice_ok.mean(),human_needed_face=t.needed_face.mean(),
                  model_audio_wrong=1-t.anchor_correct.mean(),
                  P_model_wrong_given_human_voice_wrong=1-t.anchor_correct[~t.voice_ok.astype(bool)].mean(),
                  P_model_wrong_given_human_voice_right=1-t.anchor_correct[t.voice_ok.astype(bool)].mean())
        fixed=(t.anchor_correct==0)&(t.target_correct==1)
        base["P_video_fixes_given_needed_face"]=fixed[t.needed_face.astype(bool)].mean()
        base["P_video_fixes_given_not_needed"]=fixed[~t.needed_face.astype(bool)].mean()
        for r in ("uncertainty_maxprob","gain_logistic","oracle"):
            m=_buy_mask(sc[r],t.available.to_numpy(),0.25,np.random.default_rng(s))
            rows.append(base|dict(router=r,auroc_human_voice_wrong=roc_auc_score(~t.voice_ok.astype(bool),sc[r]),
                auroc_needed_face=roc_auc_score(t.needed_face.astype(bool),sc[r]),
                needed_face_rate_in_bought=t.needed_face[m].mean(),enrichment=t.needed_face[m].mean()/max(t.needed_face.mean(),1e-9)))
d=pd.DataFrame(rows); d.to_csv(os.environ.get("OUT", "results/hsen/cp3_cremad_human_perception.csv"),index=False)
g=d.groupby(["arm","router"]).mean(numeric_only=True)
pd.set_option("display.width",250)
print(d.groupby("arm")[["human_voice_wrong","human_needed_face","model_audio_wrong","P_model_wrong_given_human_voice_wrong","P_model_wrong_given_human_voice_right","P_video_fixes_given_needed_face","P_video_fixes_given_not_needed"]].mean().round(3).T.to_string())
print(); print(g[["auroc_human_voice_wrong","auroc_needed_face","needed_face_rate_in_bought","enrichment"]].round(3).to_string())
