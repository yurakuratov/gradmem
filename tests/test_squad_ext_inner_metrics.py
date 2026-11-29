from types import SimpleNamespace

import numpy as np
import pytest

from run_gradmemgpt_on_squad_ext import compute_passage_metrics


@pytest.mark.parametrize("rouge", [False, True])
def test_grouped_inner_metrics_and_counts(rouge):
    counts = np.array([[2, 4, 1, 2], [3, 4, 1, 2]], dtype=float)
    if rouge:
        counts = np.column_stack((counts, [1.0, 2.0]))
    stats = np.array([
        [1, 2, 4, 1, 3, 5, 2, 6, 8, 4],
        [3, 4, 9, 0.5, 5, 7, 1, 8, 10, 3],
    ])
    metrics = compute_passage_metrics(SimpleNamespace(predictions=(counts, stats)))
    assert metrics["token_accuracy"] == pytest.approx(5 / 8)
    assert metrics["inner_loss"] == pytest.approx(2)
    assert metrics["inner_grad_norm"] == pytest.approx(3)
    assert metrics["inner_grad_norm_max"] == pytest.approx(9)
    assert metrics["inner_grad_norm_min"] == pytest.approx(0.5)
    assert metrics["delta_mem_norm_mean"] == pytest.approx(7)
    assert metrics["delta_mem_norm_max"] == pytest.approx(10)
    assert metrics["delta_mem_norm_min"] == pytest.approx(3)
    assert ("rouge_l_f1" in metrics) == rouge
