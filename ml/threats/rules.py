"""
Plain rules that name a likely payment attack.

They sit beside the model. A rule can raise the recommended action and never lower it, so a known attack
is caught even when the model is unsure. Honest payments can trip a rule too (a friend asking to split a
bill, say), so a single signal asks for a check; two signals together, or a swapped receiver, recommend a block.
"""

AMOUNT_CHANGE_LIMIT = 0.20   # tips and delivery fees stay under this

RULES = [
    ("COPIED_PAYMENT", "Copied payment", lambda f: f["ref_reused"] > 0,
     "This payment reference was already used in a completed payment."),
    ("FAKE_REQUEST", "Fake request", lambda f: f["request_after_payment"] > 0,
     "Someone this customer has never paid asked for money minutes after a real payment."),
    ("CHANGED_MIDWAY", "Changed midway", lambda f: f["receiver_changed"] > 0 or f["amount_changed_ratio"] > AMOUNT_CHANGE_LIMIT,
     "The receiver or amount is different from what the customer first saw."),
    ("UNSAFE_REDIRECT", "Unsafe redirect", lambda f: f["untrusted_redirect"] > 0,
     "The payment was completed on a page that is not a known payment page."),
    ("DEVICE_SWITCH", "Device switch", lambda f: f["session_device_changed"] > 0,
     "The payment was started on one device and finished on another."),
]


def evaluate_threats(features) -> dict:
    """{"flags": [{rule_id, name, message}], "action": recommended minimum action or None}"""
    flags = [{"rule_id": rid, "name": name, "message": msg} for rid, name, hit, msg in RULES if hit(features)]
    action = None
    if flags:
        block = len(flags) > 1 or features["receiver_changed"] > 0
        action = "BLOCK" if block else "STEP_UP_VERIFICATION"
    return {"flags": flags, "action": action}
