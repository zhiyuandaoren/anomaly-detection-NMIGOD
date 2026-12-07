"""Check production propagation parity and evaluation-label independence."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch

from run_multiseed import GCN_KW
from run_rare10_study import OUT, VARIANTS, fit_scores, masks, prepare_graphs, source, split

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("production_ne_gcn", ROOT / "NE_GCN/detector.py")
production = importlib.util.module_from_spec(spec)
spec.loader.exec_module(production)
torch.set_num_threads(2)
content = prepare_graphs("zoo")
checks = []
for mode in VARIANTS:
    with contextlib.redirect_stdout(io.StringIO()):
        model = production.AnomalyDetectionFramework(random_state=42, propagation_mode=mode, **GCN_KW)
        model.device = torch.device('cpu')
        model.df_raw = pd.read_csv(source("zoo"))
        model.target_column, model.anomaly_values = "class", ["anomaly"]
        model.preprocess_data()
        model._compute_attribute_statistics()
        counts, entropy = model._compute_neighborhood_entropy()
        e = (entropy - entropy.min()) / max(float(np.ptp(entropy)), 1e-12)
        x = np.hstack([model.X_gcn_np, e[:, None]]).astype(np.float32)
        ii, jj = model._find_knn_pairs(x)
        model._compute_nmi_weights(ii, jj, counts, entropy)
        model._build_knn_adj(ii, jj, model._w_knn)
        graph = model.propagation_graphs(ii, jj, entropy, (mode,))[mode]
    actual = graph.cpu().to_dense()
    expected = content["graphs"][mode].to_dense()
    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-7), mode
    assert torch.allclose(actual, actual.T, atol=1e-7)
    assert torch.isfinite(actual).all() and (actual >= 0).all()
    np.testing.assert_array_equal(x, content["x"].numpy())
    checks.append("production_graph_parity_" + mode)

original = content["graphs"]["original"]
assert torch.allclose(production.retain_self(original, 0).to_dense(), original.to_dense())
assert torch.allclose(production.retain_self(original, .5).to_dense(), .5 * original.to_dense() + .5 * torch.eye(original.shape[0]))
for invalid in (-.1, 1, float("nan")):
    try:
        production.retain_self(original, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid retention accepted")
checks.append("retention_algebra_and_range")

y = content["y"]
labeled, evaluation = split(y, 42)
for mode in ("original", "retain025"):
    with contextlib.redirect_stdout(io.StringIO()):
        model = production.AnomalyDetectionFramework(random_state=42, propagation_mode=mode, **GCN_KW)
        model.device = torch.device('cpu')
        model.df_raw = pd.read_csv(source("zoo"))
        model.target_column, model.anomaly_values = "class", ["anomaly"]
        model.preprocess_data()
        model._split_data = MethodType(lambda self: masks(self, labeled, evaluation), model)
        model.train_model()
        model.get_anomaly_scores()
    expected = fit_scores(content, mode, labeled, 42)
    np.testing.assert_allclose(model.scores, expected, rtol=1e-6, atol=1e-7)
    altered = dict(content)
    altered["y"] = y.copy()
    altered["y"][evaluation] = 1 - altered["y"][evaluation]
    blinded = fit_scores(altered, mode, labeled, 42)
    np.testing.assert_array_equal(expected, blinded)
    checks.append("fit_parity_and_heldout_label_independence_" + mode)

(OUT / "implementation_verification.json").write_text(json.dumps({"passed": checks}, indent=2), encoding="utf-8")
print(f"Passed {len(checks)} propagation, fitting, and label-independence checks")
