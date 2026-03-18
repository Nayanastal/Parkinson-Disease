

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings('ignore')

# ── Optional imports with graceful fallbacks ──────────────
try:
    from ucimlrepo import fetch_ucirepo
    HAS_UCI = True
except ImportError:
    HAS_UCI = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("⚠️  imbalanced-learn not found → pip install imbalanced-learn")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("⚠️  shap not found → pip install shap")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  xgboost not found → pip install xgboost")

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, matthews_corrcoef
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
GRAPH_DIR   = "static/graphs"
MODEL_DIR   = "model"
RANDOM_SEED = 42
os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)

PAL = {
    "primary":   "#6C63FF",
    "secondary": "#FF6584",
    "accent":    "#43E97B",
    "warning":   "#F7971E",
    "bg":        "#0F0F1A",
    "card":      "#1A1A2E",
    "text":      "#E0E0E0",
}
MCOLORS = ["#6C63FF", "#FF6584", "#43E97B", "#F7971E"]

def dark_style():
    plt.rcParams.update({
        "figure.facecolor": PAL["bg"],   "axes.facecolor":   PAL["card"],
        "axes.edgecolor":   "#333355",   "axes.labelcolor":  PAL["text"],
        "axes.titlecolor":  PAL["text"], "xtick.color":      PAL["text"],
        "ytick.color":      PAL["text"], "text.color":       PAL["text"],
        "grid.color":       "#333355",   "grid.linestyle":   "--",
        "grid.alpha":       0.5,         "legend.facecolor": PAL["card"],
        "legend.edgecolor": "#333355",   "font.family":      "DejaVu Sans",
        "font.size":        11,          "axes.titlesize":   14,
        "axes.titleweight": "bold",
    })

dark_style()

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{GRAPH_DIR}/{name}", dpi=150, bbox_inches='tight',
                facecolor=PAL["bg"])
    plt.close()
    print(f"      Saved: {name}")

# ─────────────────────────────────────────────
#  1. LOAD DATA
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  PARKINSON'S DETECTION — TRAINING PIPELINE v2")
print("="*60)
print("\n[1/9] Loading dataset...")

loaded = False
if HAS_UCI:
    try:
        ds = fetch_ucirepo(id=174)
        X  = ds.data.features
        y  = ds.data.targets.squeeze()
        # Rename to full UCI names — prevents duplicate column names (Jitter/Shimmer)
        full_names = [
            'MDVP:Fo(Hz)','MDVP:Fhi(Hz)','MDVP:Flo(Hz)',
            'MDVP:Jitter(%)','MDVP:Jitter(Abs)','MDVP:RAP','MDVP:PPQ',
            'Jitter:DDP','MDVP:Shimmer','MDVP:Shimmer(dB)',
            'Shimmer:APQ3','Shimmer:APQ5','MDVP:APQ','Shimmer:DDA',
            'NHR','HNR','RPDE','DFA','spread1','spread2','D2','PPE'
        ]
        X.columns = full_names
        print(f"      ✅ UCI dataset: {X.shape[0]} samples, {X.shape[1]} features")
        loaded = True
    except Exception as e:
        print(f"      UCI failed ({e})")

if not loaded:
    print("      Using synthetic fallback data...")
    np.random.seed(RANDOM_SEED)
    cols = [
        'MDVP:Fo(Hz)','MDVP:Fhi(Hz)','MDVP:Flo(Hz)',
        'MDVP:Jitter(%)','MDVP:Jitter(Abs)','MDVP:RAP','MDVP:PPQ',
        'Jitter:DDP','MDVP:Shimmer','MDVP:Shimmer(dB)',
        'Shimmer:APQ3','Shimmer:APQ5','MDVP:APQ','Shimmer:DDA',
        'NHR','HNR','RPDE','DFA','spread1','spread2','D2','PPE'
    ]
    n = 195
    X = pd.DataFrame(np.random.randn(n, len(cols)), columns=cols)
    y = pd.Series(np.random.choice([0,1], n, p=[0.25, 0.75]))

feature_names = list(X.columns)
print(f"      Class dist: {dict(y.value_counts().sort_index())}")

# ─────────────────────────────────────────────
#  2. EDA GRAPHS
# ─────────────────────────────────────────────
print("\n[2/9] EDA graphs...")

# 01 — Class Distribution + Boxplots
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("EDA — Class Distribution & Feature Value Spread", fontsize=15, fontweight='bold')
counts = y.value_counts().sort_index()
wedges, texts, autotexts = axes[0].pie(
    counts, labels=["Healthy (0)", "Parkinson's (1)"],
    colors=[PAL["accent"], PAL["secondary"]],
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor=PAL["bg"], linewidth=2.5))
for at in autotexts:
    at.set_color('white'); at.set_fontsize(13); at.set_fontweight('bold')
axes[0].set_title("Original Class Distribution", pad=12)

box_feats = [f for f in ['MDVP:Fo(Hz)','HNR','RPDE','DFA','PPE'] if f in X.columns]
df_box = pd.concat([X[box_feats], y.rename('status')], axis=1).melt(
    id_vars='status', var_name='Feature', value_name='Value')
sns.boxplot(data=df_box, x='Feature', y='Value', hue='status',
            palette={0: PAL["accent"], 1: PAL["secondary"]}, ax=axes[1], width=0.6)
axes[1].set_title("Feature Distribution by Class")
axes[1].set_xlabel(""); axes[1].tick_params(axis='x', rotation=20)
axes[1].legend(title='Status', labels=["Healthy","Parkinson's"])
savefig("01_eda.png")

# 02 — Correlation Heatmap
fig, ax = plt.subplots(figsize=(16, 13))
corr = pd.concat([X, y.rename('status')], axis=1).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap=sns.diverging_palette(260, 20, as_cmap=True),
            center=0, linewidths=0.4, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Feature Correlation Matrix", pad=15, fontsize=16)
ax.tick_params(axis='x', rotation=45)
savefig("02_correlation.png")

# ─────────────────────────────────────────────
#  3. SPLIT + SMOTE
# ─────────────────────────────────────────────
print("\n[3/9] Preprocessing + SMOTE...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

if HAS_SMOTE:
    smote = SMOTE(random_state=RANDOM_SEED)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
    print(f"      Before: {dict(pd.Series(y_train).value_counts().sort_index())}")
    print(f"      After:  {dict(pd.Series(y_train_res).value_counts().sort_index())}")
else:
    X_train_res, y_train_res = X_train_sc, y_train

# 03 — SMOTE Before/After
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("SMOTE — Class Imbalance Correction", fontsize=15, fontweight='bold')
for ax, (cnt, ttl) in zip(axes, [
    (pd.Series(y_train).value_counts().sort_index(), "Before SMOTE"),
    (pd.Series(y_train_res).value_counts().sort_index(), "After SMOTE"),
]):
    bars = ax.bar(["Healthy","Parkinson's"], cnt.values,
                  color=[PAL["accent"], PAL["secondary"]], width=0.45, edgecolor='none')
    for b, v in zip(bars, cnt.values):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, str(v),
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    ax.set_title(ttl); ax.set_ylabel("Count"); ax.grid(axis='y')
    ax.set_ylim(0, max(pd.Series(y_train_res).value_counts().values)*1.2)
savefig("03_smote_balance.png")

# 04 — ANOVA Feature Importance
selector = SelectKBest(f_classif, k='all')
selector.fit(X_train_res, y_train_res)
scores = pd.Series(selector.scores_, index=feature_names).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(13, 6))
ax.barh(scores.index[::-1], scores.values[::-1],
        color=[PAL["primary"] if v > scores.mean() else PAL["secondary"]
               for v in scores.values[::-1]],
        edgecolor='none', height=0.65)
ax.axvline(scores.mean(), color=PAL["warning"], linestyle='--',
           lw=1.5, label=f'Mean ({scores.mean():.1f})')
ax.set_xlabel("ANOVA F-Score")
ax.set_title("Feature Importance — ANOVA F-Score (post-SMOTE)")
ax.legend(); ax.grid(axis='x')
savefig("04_feature_importance.png")

# ─────────────────────────────────────────────
#  4. TRAIN MODELS
# ─────────────────────────────────────────────
print("\n[4/9] Training models...")

model_defs = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "SVM":                 SVC(kernel='rbf', probability=True, random_state=RANDOM_SEED),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
}
if HAS_XGB:
    model_defs["XGBoost"] = XGBClassifier(
        n_estimators=200, learning_rate=0.05,
        eval_metric='logloss', random_state=RANDOM_SEED, verbosity=0)

models   = {}
results  = {}
cv_scores = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

for name, mdl in model_defs.items():
    mdl.fit(X_train_res, y_train_res)
    models[name] = mdl
    yp = mdl.predict(X_test_sc)
    yb = mdl.predict_proba(X_test_sc)[:, 1]
    cv = cross_val_score(mdl, X_train_res, y_train_res, cv=skf, scoring='accuracy', n_jobs=-1)
    results[name] = {
        "Accuracy":  accuracy_score(y_test, yp),
        "Precision": precision_score(y_test, yp, zero_division=0),
        "Recall":    recall_score(y_test, yp, zero_division=0),
        "F1-Score":  f1_score(y_test, yp, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, yb),
        "MCC":       matthews_corrcoef(y_test, yp),
        "y_pred": yp, "y_proba": yb,
    }
    cv_scores[name] = cv
    print(f"      {name:<25} Acc={results[name]['Accuracy']:.4f}  "
          f"AUC={results[name]['ROC-AUC']:.4f}  MCC={results[name]['MCC']:.4f}")

model_names  = list(results.keys())
mc = MCOLORS[:len(model_names)]

# ─────────────────────────────────────────────
#  5. RESULT GRAPHS
# ─────────────────────────────────────────────
print("\n[5/9] Result graphs...")

# 05 — Model Comparison
metrics = ["Accuracy","Precision","Recall","F1-Score","ROC-AUC"]
x       = np.arange(len(metrics))
w       = 0.8 / len(model_names)
fig, ax = plt.subplots(figsize=(15, 6))
for i, (nm, col) in enumerate(zip(model_names, mc)):
    vals = [results[nm][m] for m in metrics]
    bars = ax.bar(x+i*w, vals, w, label=nm, color=col, alpha=0.88, edgecolor='none', zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
                f"{v:.2f}", ha='center', va='bottom', fontsize=8)
ax.set_xticks(x + w*(len(model_names)-1)/2)
ax.set_xticklabels(metrics); ax.set_ylim(0, 1.12); ax.set_ylabel("Score")
ax.set_title("Model Comparison — SMOTE-Balanced Training")
ax.legend(loc='lower right'); ax.grid(axis='y', zorder=0)
savefig("05_model_comparison.png")

# 06 — MCC Comparison
fig, ax = plt.subplots(figsize=(10, 5))
mcc_vals = [results[n]["MCC"] for n in model_names]
bars = ax.bar(model_names, mcc_vals, color=mc, edgecolor='none', width=0.5)
for b, v in zip(bars, mcc_vals):
    ax.text(b.get_x()+b.get_width()/2,
            b.get_height()+0.01 if v>=0 else b.get_height()-0.04,
            f"{v:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.axhline(0, color='white', lw=0.8, alpha=0.4)
ax.set_ylabel("MCC"); ax.set_title("Matthews Correlation Coefficient (Imbalance-Robust)")
ax.set_ylim(min(0, min(mcc_vals))-0.1, 1.1)
ax.tick_params(axis='x', rotation=10); ax.grid(axis='y')
savefig("06_mcc_comparison.png")

# 07 — ROC Curves
fig, ax = plt.subplots(figsize=(9, 7))
for (nm, res), col in zip(results.items(), mc):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, color=col, lw=2.2, label=f"{nm}  (AUC={res['ROC-AUC']:.3f})")
ax.plot([0,1],[0,1],'w--',lw=1.2,alpha=0.4,label="Random")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models"); ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
savefig("07_roc_curves.png")

# 08 — Confusion Matrices
ncols = min(len(model_names), 2); nrows = (len(model_names)+1)//2
fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5*nrows))
fig.suptitle("Confusion Matrices", fontsize=15, fontweight='bold')
axes_flat = axes.ravel() if hasattr(axes,'ravel') else [axes]
for ax, (nm, res), col in zip(axes_flat, results.items(), mc):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt='d',
                cmap=sns.light_palette(col, as_cmap=True), ax=ax,
                linewidths=1, linecolor=PAL["bg"],
                xticklabels=["Healthy","PD"], yticklabels=["Healthy","PD"], cbar=False)
    ax.set_title(f"{nm}  Acc={res['Accuracy']:.3f}  MCC={res['MCC']:.3f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for ax in axes_flat[len(model_names):]: ax.set_visible(False)
plt.tight_layout(rect=[0,0,1,0.96])
savefig("08_confusion_matrices.png")

# 09 — CV Distribution
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
cv_melt = pd.DataFrame(cv_scores).melt(var_name='Model', value_name='CV Accuracy')
sns.violinplot(data=cv_melt, x='Model', y='CV Accuracy',
               palette=dict(zip(model_names, mc)), ax=axes[0], inner='box', cut=0)
axes[0].set_title("5-Fold CV Distribution"); axes[0].tick_params(axis='x', rotation=15)
axes[0].set_ylim([0.5,1.05]); axes[0].grid(axis='y')
means = [cv_scores[n].mean() for n in model_names]
stds  = [cv_scores[n].std()  for n in model_names]
axes[1].bar(model_names, means, yerr=stds, capsize=6, color=mc, alpha=0.85, edgecolor='none',
            error_kw=dict(ecolor=PAL["text"], lw=2))
for i,(m,s) in enumerate(zip(means,stds)):
    axes[1].text(i, m+s+0.01, f"{m:.3f}", ha='center', fontsize=10, fontweight='bold')
axes[1].set_ylim([0,1.15]); axes[1].set_title("Mean CV Accuracy ± Std")
axes[1].tick_params(axis='x', rotation=15); axes[1].grid(axis='y')
savefig("09_cv_scores.png")

# 10 — Summary Heatmap (with MCC)
summary = pd.DataFrame(
    {n: {m: results[n][m] for m in ["Accuracy","Precision","Recall","F1-Score","ROC-AUC","MCC"]}
     for n in model_names}).T
fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(summary.astype(float), annot=True, fmt='.4f',
            cmap=sns.color_palette("viridis", as_cmap=True), ax=ax,
            linewidths=0.5, linecolor=PAL["bg"], cbar_kws={"shrink":0.8}, vmin=0.6, vmax=1.0)
ax.set_title("Summary Heatmap — All Models × All Metrics (incl. MCC)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
savefig("10_summary_heatmap.png")

# ─────────────────────────────────────────────
#  6. BEST MODEL: Learning Curve + RF Importance
# ─────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]['ROC-AUC'])
best_model = models[best_name]
print(f"\n[6/9] Best model: {best_name}")

train_sizes, tr_sc, val_sc = learning_curve(
    best_model, X_train_res, y_train_res,
    cv=skf, n_jobs=-1, scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10))
fig, ax = plt.subplots(figsize=(10, 6))
trm=tr_sc.mean(1); trs=tr_sc.std(1); vm=val_sc.mean(1); vs=val_sc.std(1)
ax.plot(train_sizes,trm,'o-',color=PAL["primary"],lw=2.5,label='Training')
ax.fill_between(train_sizes,trm-trs,trm+trs,alpha=0.15,color=PAL["primary"])
ax.plot(train_sizes,vm,'s-',color=PAL["secondary"],lw=2.5,label='Validation')
ax.fill_between(train_sizes,vm-vs,vm+vs,alpha=0.15,color=PAL["secondary"])
ax.set_xlabel("Training Samples"); ax.set_ylabel("Accuracy")
ax.set_title(f"Learning Curve — {best_name}")
ax.legend(); ax.grid(True,alpha=0.4); ax.set_ylim([0.5,1.05])
savefig("11_learning_curve.png")

# RF Feature Importance
rf = models.get("Random Forest", best_model)
if hasattr(rf, 'feature_importances_'):
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.barh(imp.index[::-1], imp.values[::-1],
            color=PAL["primary"], edgecolor='none', height=0.65)
    ax.axvline(imp.mean(), color=PAL["warning"], linestyle='--',
               lw=1.5, label=f'Mean ({imp.mean():.4f})')
    ax.set_xlabel("Importance"); ax.set_title("Random Forest — Feature Importance")
    ax.legend(); ax.grid(axis='x')
    savefig("12_rf_feature_importance.png")

# ─────────────────────────────────────────────
#  7. SHAP
# ─────────────────────────────────────────────
print(f"\n[7/9] SHAP explainability...")
shap_explainer_obj = None

if HAS_SHAP:
    try:
        shap_model = models.get("Random Forest", best_model)
        explainer  = shap.TreeExplainer(shap_model)
        sv_raw     = explainer.shap_values(X_test_sc)

        # ── Robust SHAP extraction for all API versions ──────────────
        # Old SHAP (<0.40): list of 2 arrays, each (n_samples, n_features)
        # New SHAP (≥0.40): single ndarray (n_samples, n_features, n_classes)
        #                   OR still a list depending on model
        if isinstance(sv_raw, list):
            # list[0] = class-0 values, list[1] = class-1 values
            sv = np.array(sv_raw[1])          # (n_samples, n_features)
        elif isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
            # shape (n_samples, n_features, n_classes) → take class-1 slice
            sv = sv_raw[:, :, 1]              # (n_samples, n_features)
        else:
            sv = np.array(sv_raw)             # already (n_samples, n_features)

        # Safety check — must be 2-D (n_samples × n_features)
        if sv.ndim != 2 or sv.shape[1] != len(feature_names):
            raise ValueError(
                f"Unexpected SHAP value shape {sv.shape}; "
                f"expected (n_samples, {len(feature_names)})"
            )

        print(f"      SHAP values shape: {sv.shape}  ✅")

        # SHAP Beeswarm / Summary
        fig = plt.figure(figsize=(12, 8), facecolor=PAL["bg"])
        shap.summary_plot(sv, X_test_sc, feature_names=feature_names,
                          show=False, plot_type='dot')
        for ax_ in plt.gcf().axes:
            ax_.set_facecolor(PAL["card"])
            ax_.tick_params(colors=PAL["text"])
            ax_.xaxis.label.set_color(PAL["text"])
            ax_.yaxis.label.set_color(PAL["text"])
        plt.suptitle("SHAP Summary — Feature Impact on Predictions",
                     color=PAL["text"], fontsize=13, fontweight='bold', y=1.01)
        savefig("13_shap_summary.png")

        # SHAP Mean Absolute Bar — now guaranteed 2-D so mean(axis=0) → 1-D
        shap_mean = pd.Series(np.abs(sv).mean(axis=0), index=feature_names).sort_values()
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(shap_mean.index, shap_mean.values,
                color=[PAL["primary"] if v > shap_mean.mean() else PAL["secondary"]
                       for v in shap_mean.values],
                edgecolor='none', height=0.65)
        ax.axvline(shap_mean.mean(), color=PAL["warning"], linestyle='--',
                   lw=1.5, label=f'Mean ({shap_mean.mean():.4f})')
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("SHAP Feature Importance — Mean Absolute Impact")
        ax.legend(); ax.grid(axis='x')
        savefig("14_shap_bar.png")

        # Save explainer + background for per-prediction SHAP
        joblib.dump(explainer,    f"{MODEL_DIR}/shap_explainer.pkl")
        bg_idx = np.random.choice(len(X_train_res), min(50, len(X_train_res)), replace=False)
        joblib.dump(X_train_res[bg_idx], f"{MODEL_DIR}/shap_background.pkl")
        shap_explainer_obj = explainer
        print(f"      ✅ SHAP done — explainer saved  (shap v{shap.__version__})")
    except Exception as e:
        import traceback
        print(f"      ⚠️  SHAP error: {e}")
        traceback.print_exc()
        HAS_SHAP = False
else:
    print("      Skipped (shap not installed)")

# ─────────────────────────────────────────────
#  8. SAVE ARTIFACTS
# ─────────────────────────────────────────────
print(f"\n[8/9] Saving artifacts...")
joblib.dump(best_model,    f"{MODEL_DIR}/best_model.pkl")
joblib.dump(scaler,        f"{MODEL_DIR}/scaler.pkl")
joblib.dump(feature_names, f"{MODEL_DIR}/feature_names.pkl")

meta = {
    "best_model":     best_name,
    "features":       feature_names,
    "smote_applied":  HAS_SMOTE,
    "shap_available": HAS_SHAP,
    "test_accuracy":  float(results[best_name]["Accuracy"]),
    "roc_auc":        float(results[best_name]["ROC-AUC"]),
    "f1_score":       float(results[best_name]["F1-Score"]),
    "mcc":            float(results[best_name]["MCC"]),
    "all_results": {
        n: {k: float(v) for k,v in r.items()
            if isinstance(v, (float, int, np.floating))}
        for n, r in results.items()
    }
}
with open(f"{MODEL_DIR}/metadata.json","w") as f:
    json.dump(meta, f, indent=2)

print(f"\n[9/9] ✅ Training Complete!")
print(f"      Best  : {best_name}")
print(f"      Acc   : {results[best_name]['Accuracy']:.4f}")
print(f"      AUC   : {results[best_name]['ROC-AUC']:.4f}")
print(f"      F1    : {results[best_name]['F1-Score']:.4f}")
print(f"      MCC   : {results[best_name]['MCC']:.4f}")
print(f"      SMOTE : {'✅' if HAS_SMOTE else '❌'}")
print(f"      SHAP  : {'✅' if HAS_SHAP else '❌'}")
print("\n" + "="*60)
print("  Run:  python app.py  →  http://localhost:5000")
print("="*60 + "\n")
