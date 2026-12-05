from treatgraph.correlate.case_key import compute_stable_case_key


def test_stable_case_key_is_order_independent_for_entities():
    k1 = compute_stable_case_key("lanl:auth:10", ["u1", "h2", "h1"])
    k2 = compute_stable_case_key("lanl:auth:10", ["h1", "u1", "h2", "u1"])
    assert k1 == k2
