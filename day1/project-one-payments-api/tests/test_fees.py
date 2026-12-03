from src.fees import interchange_fee

def test_fee_on_1000():
    assert interchange_fee(1000) == 13.50

def test_fee_on_250():
    assert interchange_fee(250) == 5.25

def test_fee_on_zero_is_flat_only():
    assert interchange_fee(0) == 2.50

def test_fee_rounds_half_up():
    # 0.5 * 0.011 + 2.50 = 2.5055 -> 2.51
    assert interchange_fee(0.5) == 2.51
    # 10.5 * 0.011 + 2.50 = 2.6155 -> 2.62
    assert interchange_fee(10.5) == 2.62
