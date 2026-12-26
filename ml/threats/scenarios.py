"""
Ready-made payments for the attack simulator: one ordinary payment and one of each attack.

They are requests for POST /risk/evaluate, scored by whichever model is serving. Nothing here says what
the answer should be. Everyone and everything in them is made up.
"""

from datetime import datetime, timedelta, timezone

from ml.features.threat_features import TRUSTED_HOSTS

CUSTOMER, FRIEND, SHOP = "cust_demo", "person_arjun", "shop_corner"


def _payment(pid, when, **changes):
    row = {
        "transaction_id": pid, "customer_id": CUSTOMER, "merchant_id": SHOP, "merchant_category": "grocery_pos",
        "timestamp": when.isoformat(), "amount": 640.0, "device_id": "dev_phone", "geo_region": "region_04",
        "payment_method": "upi", "status": "success", "account_created": "2024-03-01T00:00:00+00:00",
        "initiated_by": "payer", "payment_ref": f"ref_{pid}", "redirect_host": None,
    }
    row.update(changes)
    row.setdefault("counterparty_id", row["merchant_id"])
    row.setdefault("intent_receiver", row["counterparty_id"])
    row.setdefault("intent_amount", row["amount"])
    row.setdefault("session_device", row["device_id"])
    return row


def scenarios(now=None) -> list:
    now = (now or datetime.now(timezone.utc)).replace(hour=13, minute=0, second=0, microsecond=0) - timedelta(days=1)
    history = [_payment(f"past_{i}", now - timedelta(days=24 - 2 * i, minutes=17 * i), amount=560.0 + 35 * (i % 5),
                        merchant_id=FRIEND if i % 3 == 0 else SHOP,
                        merchant_category="person" if i % 3 == 0 else "grocery_pos") for i in range(12)]
    real = _payment("real", now, amount=2000.0, merchant_id=FRIEND, merchant_category="person")
    soon = now + timedelta(seconds=40)
    make = lambda pid, when=soon, **kw: _payment(pid, when, **kw)

    cases = [
        ("normal", "Normal payment", "The customer pays a friend they have paid before, from their own phone.",
         history, make("normal", amount=610.0, merchant_id=FRIEND, merchant_category="person")),
        ("copied_payment", "Copied payment", "₹2,000 goes to Arjun. Forty seconds later the same payment is sent again, with its reference copied.",
         history + [real], make("copy", amount=2000.0, merchant_id=FRIEND, merchant_category="person",
                                payment_ref=real["payment_ref"], device_id="dev_unknown")),
        ("fake_request", "Fake request", "Right after a real payment, a stranger sends a request that looks like part of it.",
         history + [real], make("request", amount=8500.0, merchant_id="person_stranger", merchant_category="person",
                                initiated_by="request")),
        ("changed_midway", "Man in the middle", "The customer approves ₹1,200 to the shop. On the way, the receiver and the amount are changed.",
         history, make("midway", amount=6400.0, merchant_id="person_stranger", merchant_category="person",
                       intent_receiver=SHOP, intent_amount=1200.0)),
        ("unsafe_redirect", "Popup or redirect", "A popup moves the customer from the real payment page to a look-alike page.",
         history, make("popup", amount=3200.0, payment_method="card", redirect_host="pay-verify.example", intent_amount=1600.0)),
        ("device_switch", "Session takeover", "The payment starts on the customer's phone and is finished on a device nobody has seen, far away.",
         history, make("takeover", amount=4800.0, device_id="dev_unknown", session_device="dev_phone",
                       geo_region="region_17", redirect_host=TRUSTED_HOSTS[0])),
    ]
    return [{"id": i, "title": t, "story": s, "request": {"transaction": txn, "prior_transactions": prior}}
            for i, t, s, prior, txn in cases]
