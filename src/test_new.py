import joblib

model = joblib.load("models/baseline.joblib")

samples = [
    # Real style khabrein (Reuters style mein nahi)
    "The finance ministry announced a new budget plan, saying taxes on imports will be reviewed next quarter.",
    "Heavy rain caused flooding in several areas of Karachi, according to the city administration.",
    "Scientists at the university published a study showing that regular exercise improves sleep quality.",
    "The central bank kept interest rates unchanged and said inflation is expected to ease this year.",
    # Fake style
    "Shocking! Doctors hate this one trick, watch the video before it gets deleted.",
    "You won't believe what this celebrity just said about the government, read more.",
    # Jhooti khabrein lekin serious tone mein
    "The government has secretly banned all mobile phones from next month, according to officials.",
    "NASA confirmed that the moon will disappear from the sky for three days next week.",
]

for text in samples:
    proba = model.predict_proba([text])[0]
    label = "Real" if proba[1] > 0.5 else "Fake"
    print(f"{label} ({max(proba):.2f}) -> {text[:70]}")