import pytest
from textrag_lab.reporting.paper_export import holm_adjust, comparability_report, statistical_summary
from test_comparison_statistics import make_run


def test_holm_adjustment_known_values_and_original_indices():
    # Sorted raw p values .01, .03, .04 produce .03, .06, .06.
    assert holm_adjust([(8, 0.04), (2, 0.01), (5, 0.03)]) == pytest.approx({2: 0.03, 5: 0.06, 8: 0.06})


@pytest.mark.parametrize("field", ["corpus_fingerprint", "qrels_fingerprint", "dataset_mode", "generator_model", "prompt_template_version", "temperature", "max_tokens", "random_seed", "source_fingerprint", "registry_fingerprint", "content_equivalence_policy", "deduplicate_evaluation_queries"])
def test_incompatible_pair_is_rejected(tmp_path, field):
    a = make_run(tmp_path, "a", "token_f1", {"q1": 1, "q2": 0})
    b = make_run(tmp_path, "b", "token_f1", {"q1": 1, "q2": 0})
    b[field] = "changed"
    assert not comparability_report(a, b)["comparable"]
    assert statistical_summary([a, b], ["a", "b"], "token_f1")["status"] == "non_comparable"


def test_same_size_different_query_ids_not_paired(tmp_path):
    a = make_run(tmp_path, "a", "token_f1", {"q1": 1, "q2": 0})
    b = make_run(tmp_path, "b", "token_f1", {"q1": 1, "q3": 0})
    assert "evaluated_query_ids_mismatch" in comparability_report(a, b)["issues"]
