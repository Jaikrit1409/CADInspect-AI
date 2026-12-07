from scripts.reference_anomaly import classify_component


def component(**updates):
    result = {
        "original_stencil_area": 10000,
        "identity_coverage_pct": 60.0,
        "min_coverage_pct": 40.0,
        "max_coverage_pct": 70.0,
        "identity_changed_pixels": 6000,
        "min_changed_pixels": 4000,
        "max_changed_pixels": 7000,
        "minimum_valid_fraction": 1.0,
    }
    result.update(updates)
    return result


def test_significant_change():
    assert classify_component(
        component()
    ) == "SIGNIFICANT_CHANGE"


def test_alignment_sensitive():
    assert classify_component(
        component(
            min_coverage_pct=10,
            min_changed_pixels=1000
        )
    ) == "ALIGNMENT_SENSITIVE_CHANGE"


def test_small_fragment():
    assert classify_component(
        component(original_stencil_area=200)
    ) == "INSUFFICIENT_EVIDENCE"


def test_zero_area():
    assert classify_component(
        component(original_stencil_area=0)
    ) == "NOT_ASSESSABLE"


def test_missing_coverage():
    assert classify_component(
        component(min_coverage_pct=None)
    ) == "INSUFFICIENT_EVIDENCE"


def test_invalid_alpha():
    assert classify_component(
        component(minimum_valid_fraction=0.8)
    ) == "INSUFFICIENT_EVIDENCE"


def test_no_change():
    assert classify_component(
        component(
            identity_coverage_pct=0,
            min_coverage_pct=0,
            max_coverage_pct=0,
            identity_changed_pixels=0,
            min_changed_pixels=0,
            max_changed_pixels=0
        )
    ) == "NO_CHANGE_DETECTED"


def test_limited_change():
    assert classify_component(
        component(
            identity_coverage_pct=5,
            min_coverage_pct=2,
            max_coverage_pct=8,
            identity_changed_pixels=500,
            min_changed_pixels=200,
            max_changed_pixels=800
        )
    ) == "LIMITED_CHANGE"


def test_insufficient_stable_pixel_support():
    assert classify_component(
        component(min_changed_pixels=500)
    ) == "ALIGNMENT_SENSITIVE_CHANGE"


def test_deterministic():
    sample = component()
    assert classify_component(sample) == classify_component(sample)
