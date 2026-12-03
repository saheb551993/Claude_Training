from decimal import Decimal, ROUND_HALF_UP

INTERCHANGE_RATE = Decimal("0.011")  # 1.10%
INTERCHANGE_FLAT = Decimal("2.50")


def interchange_fee(amount):
    """UniPay spec: 1.10% of amount + Rs 2.50 flat, rounded to 2 decimals."""
    fee = Decimal(str(amount)) * INTERCHANGE_RATE + INTERCHANGE_FLAT
    return float(fee.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
