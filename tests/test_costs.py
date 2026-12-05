from drift_watch.costs import CostModel


def test_paper_defaults_at_a_million_steps():
    estimate = CostModel().estimate(steps=1_000_000, escalations=0)
    assert estimate.monitor_cost == 17.0
    assert estimate.always_review_cost == 1735.0
    assert estimate.total_cost == 17.0
    assert estimate.saved == 1735.0 - 17.0


def test_estimate_combines_monitor_and_advisor():
    estimate = CostModel().estimate(steps=100, escalations=5)
    assert estimate.monitor_cost == 100 * 17 / 1_000_000
    assert estimate.advisor_cost == 5 * 1735 / 1_000_000
    assert estimate.total_cost == estimate.monitor_cost + estimate.advisor_cost
    assert estimate.always_review_cost == 100 * 1735 / 1_000_000
    assert estimate.saved == estimate.always_review_cost - estimate.total_cost


def test_saved_fraction():
    estimate = CostModel().estimate(steps=100, escalations=0)
    assert 0.98 < estimate.saved_fraction < 1.0


def test_zero_steps_is_free_and_safe():
    estimate = CostModel().estimate(steps=0, escalations=0)
    assert estimate.total_cost == 0
    assert estimate.saved_fraction == 0.0


def test_custom_prices_are_respected():
    model = CostModel(monitor_cost_per_step=0.001, advisor_cost_per_review=0.05)
    estimate = model.estimate(steps=10, escalations=2)
    assert estimate.monitor_cost == 0.01
    assert estimate.advisor_cost == 0.10
    assert estimate.always_review_cost == 0.50


def test_to_dict_shape():
    payload = CostModel().estimate(steps=3, escalations=1).to_dict()
    assert payload["steps"] == 3
    assert payload["escalations"] == 1
    for key in (
        "monitor_cost_usd",
        "advisor_cost_usd",
        "total_cost_usd",
        "always_review_cost_usd",
        "saved_usd",
        "saved_fraction",
    ):
        assert key in payload
