"""Synthetic, reproducible transaction stream. Scenario labels stay out of scoring payloads."""
import random
from datetime import datetime, timedelta, timezone


def stream(seed=42, count=500, start=None):
    rng = random.Random(seed)
    start = start or datetime.now(timezone.utc)
    cards = [f"DEMO-{i:03d}" for i in range(24)]
    base = {c: (1.30+rng.random()*.06, 103.78+rng.random()*.12) for c in cards}
    profiles = ["neighbourhood", "frequent_traveller", "high_spend", "night_worker", "online_shopper"]
    merchants = ["Groceries", "Transit", "Coffee", "Pharmacy", "Dining", "Online retail", "Independent shop"]
    categories = {"Groceries":"grocery_pos", "Transit":"travel", "Coffee":"food_dining",
                  "Pharmacy":"health_fitness", "Dining":"food_dining",
                  "Online retail":"shopping_net", "Independent shop":"misc_pos",
                  "Unknown online store":"shopping_net", "Electronics":"shopping_net",
                  "Hotel":"travel", "Mule merchant":"misc_net"}
    for i in range(count):
        card = cards[rng.randrange(len(cards))]
        profile = profiles[int(card[-3:]) % len(profiles)]
        scenario, label = "ordinary", 0
        typical = {"neighbourhood":3.1,"frequent_traveller":4.3,"high_spend":5.4,
                   "night_worker":3.4,"online_shopper":4.0}[profile]
        amount = round(rng.lognormvariate(typical, .55), 2)
        lat, lon = base[card]
        device = f"DEVICE-{card}"
        merchant = rng.choice(merchants if profile != "online_shopper" else ["Online retail", "Online retail", "Independent shop", "Groceries"])
        if i % 43 in (0, 1, 2, 3, 4) and i > 30:
            card = cards[0]
            lat, lon = base[card]
            device = f"DEVICE-{card}"
            scenario, label = "card_testing", 1
            amount = round(rng.uniform(2, 12), 2)
            merchant = "Unknown online store"
        elif i % 67 == 0 and i > 30:
            scenario, label = "account_takeover", 1
            amount = round(rng.uniform(650, 1700), 2)
            lat, lon = 51.51, -0.12
            device = f"NEW-{i}"
            merchant = "Electronics"
        elif i % 59 == 0 and i > 30:
            scenario, label = "legitimate_travel", 0
            amount = round(rng.uniform(250, 850), 2)
            lat, lon = 35.68, 139.69
            merchant = "Hotel"
        elif i % 83 in (0, 1, 2, 3) and i > 30:
            scenario, label = "shared_device_ring", 1
            card = cards[(i % 83) + 3]
            lat, lon = base[card]
            device = "RING-DEVICE-01"
            amount = round(rng.uniform(150, 450), 2)
            merchant = "Mule merchant"
        tx = {"transaction_id": f"TX-{seed}-{i:06d}", "ts": (start+timedelta(seconds=i*30)).isoformat(),
              "card_id": card, "amount": amount, "merchant": merchant, "device_id": device,
              "merchant_category": categories[merchant], "lat": lat, "lon": lon,
              "channel": "ecommerce" if "online" in merchant.lower() else "pos"}
        yield tx, label, scenario
