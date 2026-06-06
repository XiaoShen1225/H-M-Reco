"""SHAP feature audit for the LightGBM ranker."""
import sys, os, time, numpy as np, polars as pl, shap
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED, DROPPED_FEATURES
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
# torch DLL broken; provide a stub that satisfies `from torch import nn` etc.
class _FakeType(type):
    def __new__(mcs, name, bases, dct): return super().__new__(mcs, name, bases, dct)
    def __call__(cls, *a, **kw): return cls._inst
class _FakeObj(metaclass=_FakeType):
    _inst = None
    def __init__(*a, **kw): pass
    def __call__(*a, **kw): return _FakeObj
    def __getattr__(*a): return _FakeObj
    def __setattr__(*a, **kw): pass
    def __repr__(*a): return "FakeTorch"
    def __iter__(*a): return iter([])
    def __len__(*a): return 0
    def __bool__(*a): return False
    def __add__(*a): return _FakeObj
    def __sub__(*a): return _FakeObj
    def __mul__(*a): return _FakeObj
    def __truediv__(*a): return _FakeObj
_FakeObj._inst = _FakeObj

import types as _types
class _FakeModule(_types.ModuleType):
    def __init__(self, name): super().__init__(name)
    def __call__(self, *a, **kw): return self
    def __getattr__(self, name):
        try: return object.__getattribute__(self, name)
        except AttributeError: return self
    def __bool__(self): return False
    def __len__(self): return 0

_t = _FakeModule("torch")
_t.nn = _FakeModule("torch.nn")
_t.nn.functional = _FakeModule("torch.nn.functional")
_t.nn.Module = type("Module", (), {})
_t.nn.Embedding = type("Embedding", (_t.nn.Module,), {})
_t.nn.EmbeddingBag = type("EmbeddingBag", (_t.nn.Module,), {})
_t.nn.Sequential = type("Sequential", (_t.nn.Module,), {})
_t.nn.Linear = type("Linear", (_t.nn.Module,), {})
_t.nn.Parameter = type("Parameter", (), {})
_t.optim = _FakeModule("torch.optim")
_t.optim.AdamW = type("AdamW", (), {})
_t.optim.Adam = type("Adam", (), {})
_t.utils = _FakeModule("torch.utils")
_t.utils.data = _FakeModule("torch.utils.data")
_t.utils.data.Dataset = type("Dataset", (), {})
_t.utils.data.DataLoader = type("DataLoader", (), {})
_t.cuda = _FakeModule("torch.cuda")
_t.autograd = _FakeModule("torch.autograd")
_t.float32 = _FakeModule("float32")
_t.tensor = lambda *a, **kw: None

sys.modules["torch"] = _t
sys.modules["torch.nn"] = _t.nn
sys.modules["torch.nn.functional"] = _t.nn.functional
sys.modules["torch.optim"] = _t.optim
sys.modules["torch.utils"] = _t.utils
sys.modules["torch.utils.data"] = _t.utils.data
sys.modules["torch.cuda"] = _t.cuda
sys.modules["torch.autograd"] = _t.autograd

from hm_recommender.recall.fusion import MultiRecallFusion
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions
from hm_recommender.experiment import ChannelRegistry

cache_dirs = get_cache_dirs(full=False)

print("=== Phase 1: Load data ===", flush=True)
articles, customers, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
valid = transactions.filter(pl.col("t_dat") >= valid_start)

cc = CustomerCleaner().fit(customers)
ac = ArticleCleaner().fit(articles)
tc = TransactionCleaner().fit(history)
c_clean = cc.transform(customers)
a_clean = ac.transform(articles)
h_clean = tc.transform(history, filter_price=False)
v_clean = tc.transform(valid, filter_price=False)

gt = ground_truth_from_transactions(v_clean)
feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
registry = ChannelRegistry()
fusion = MultiRecallFusion.from_channel_caches(
    cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
    weights=registry.get_weights(), track_meta=True)
ranker = LGBMRanker().load(MODEL_PATH)

print(f"Features: {len(feat_builder.feature_names_)} active (DROPPED: {len(DROPPED_FEATURES)})")

# === Phase 2: Sample users & build feature matrix ===
print("\n=== Phase 2: Build feature matrix ===", flush=True)
rng = np.random.RandomState(RANDOM_SEED)
gt_users = sorted(gt.keys())
eval_ids = sorted(rng.choice(gt_users, size=min(2000, len(gt_users)), replace=False).tolist())

t0 = time.time()
cands_dict = fusion.recall_many(eval_ids)
recall_meta = fusion.get_all_recall_meta(user_ids=eval_ids)

uid_list, aid_list, label_list = [], [], []
for uid_str, aids in cands_dict.items():
    if not aids: continue
    gt_set = gt.get(uid_str, set())
    for aid in aids:
        uid_list.append(uid_str)
        aid_list.append(int(aid))
        label_list.append(1 if aid in gt_set else 0)

pairs = pl.DataFrame({"customer_id": uid_list, "article_id": aid_list})
feats_df = feat_builder.build_pair_features(pairs, recall_meta=recall_meta)
feat_cols = [c for c in feat_builder.feature_names_ if c in feats_df.columns]
print(f"Pairs: {len(feats_df):,}, features: {len(feat_cols)}, pos: {sum(label_list):,}")
print(f"Time: {time.time()-t0:.0f}s")

# Add label
feats_df = feats_df.with_columns(pl.Series("_label", label_list, dtype=pl.Int32))
X = feats_df.select(feat_cols).to_numpy(order="c")
y = np.array(label_list, dtype=np.float32)

# === Phase 3: SHAP analysis ===
print("\n=== Phase 3: SHAP analysis ===", flush=True)
t0 = time.time()
explainer = shap.TreeExplainer(ranker.model, feature_perturbation="tree_path_dependent")
# Use a subsample for speed: 5000 pairs
n_shap = min(5000, len(X))
idx = rng.choice(len(X), size=n_shap, replace=False)
X_sample = X[idx]
shap_values = explainer.shap_values(X_sample, check_additivity=False)
print(f"SHAP computed in {time.time()-t0:.0f}s")

# Per-feature mean |SHAP|
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_order = np.argsort(mean_abs_shap)[::-1]

print("\n=== Top 30 features by |SHAP| ===")
print(f"{'Rank':<5} {'Feature':<40} {'|SHAP|':<10} {'Direction':<10}")
print("-" * 65)
for i in range(min(30, len(feat_cols))):
    idx_f = shap_order[i]
    direction = "+/positive" if shap_values[:, idx_f].mean() > 0 else "-/negative"
    print(f"{i+1:<5} {feat_cols[idx_f]:<40} {mean_abs_shap[idx_f]:<10.6f} {direction:<10}")

# Bottom 5 features
print(f"\n=== Bottom 5 features by |SHAP| ===")
for i in range(1, 6):
    idx_f = shap_order[-i]
    print(f"  {feat_cols[idx_f]:<40} |SHAP|={mean_abs_shap[idx_f]:.8f}")

# === Phase 4: Feature correlation ===
print("\n=== Phase 4: Feature correlation (top 20 |SHAP| features) ===", flush=True)
top_k = 20
top_idx = shap_order[:top_k]
X_top = X_sample[:, top_idx]
corr = np.corrcoef(X_top.T)
# Find pairs with |corr| > 0.85
high_corr = []
for i in range(top_k):
    for j in range(i + 1, top_k):
        if abs(corr[i, j]) > 0.85:
            high_corr.append((feat_cols[top_idx[i]], feat_cols[top_idx[j]], corr[i, j]))
if high_corr:
    print("High-correlation pairs (|r| > 0.85):")
    for f1, f2, r in sorted(high_corr, key=lambda x: -abs(x[2])):
        print(f"  {f1} <-> {f2}: r={r:.4f}")
else:
    print("No high-correlation pairs found among top-20 features.")

# === Phase 5: Feature importance from model (gain) ===
print("\n=== Phase 5: LightGBM built-in feature importance (gain) ===")
try:
    imp_df = ranker.feature_importance()
    print(imp_df.head(20).to_pandas().to_string(index=False))
except Exception as e:
    print(f"  Error: {e}")

# === Phase 6: User group analysis ===
print("\n=== Phase 6: SHAP by user group ===", flush=True)
# Group users by whether they have any GT in candidates
has_gt = np.array(label_list)[idx]
pos_idx = np.where(has_gt == 1)[0]
neg_idx = np.where(has_gt == 0)[0]
print(f"Positive samples: {len(pos_idx)}, Negative samples: {len(neg_idx)}")

if len(pos_idx) > 50:
    shap_pos = shap_values[pos_idx]
    mean_pos = np.abs(shap_pos).mean(axis=0)
    print("\nTop 10 |SHAP| for POSITIVE samples (GT items):")
    for i in range(10):
        fi = np.argsort(mean_pos)[::-1][i]
        print(f"  {i+1}. {feat_cols[fi]:<40} |SHAP|={mean_pos[fi]:.6f}")

    print("\nTop 10 |SHAP| for NEGATIVE samples (non-GT items):")
    shap_neg = shap_values[neg_idx]
    mean_neg = np.abs(shap_neg).mean(axis=0)
    for i in range(10):
        fi = np.argsort(mean_neg)[::-1][i]
        print(f"  {i+1}. {feat_cols[fi]:<40} |SHAP|={mean_neg[fi]:.6f}")

    # Features that work differently on pos vs neg
    print("\nFeatures with largest pos/neg |SHAP| ratio difference:")
    eps = 1e-10
    ratios = []
    for i in range(len(feat_cols)):
        r = (mean_pos[i] + eps) / (mean_neg[i] + eps)
        ratios.append((feat_cols[i], mean_pos[i], mean_neg[i], r))
    ratios.sort(key=lambda x: -abs(np.log(x[3])))
    for f, mp, mn, r in ratios[:10]:
        direction = "pos-dominant" if r > 1 else "neg-dominant"
        print(f"  {f:<40} pos={mp:.6f} neg={mn:.6f} ratio={r:.2f} [{direction}]")

print(f"\nDone.")
