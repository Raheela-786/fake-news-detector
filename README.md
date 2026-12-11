# fake-news-detector
A fake news detection project built in stages: a classic ML baseline,
a transformer model, and an evidence-based AI agent.

## Phase 1: Baseline (done)
- **Dataset:** ISOT Fake and Real News (Kaggle, Clément Bisaillon)
- **Pipeline:** text cleaning, TF-IDF (1-2 grams), Logistic Regression
- **Data:** 38,285 articles after removing duplicates
- **Results:** Accuracy 98%, F1 0.98 (both classes)

![Confusion Matrix](eval/confusion_matrix.png)

## What the model actually learned
The top-weighted words show the model learns source style, not facts:
- Real: "told reuters", "spokesman", weekday names (Reuters writing style)
- Fake: "featured image", "getty images", "watch" (blog formatting)

So the high accuracy reflects dataset bias, not real fact-checking ability.
Phase 3 addresses this with an evidence-based agent.
## Testing on new text (limitations)
I tested the baseline on 8 hand-written sentences outside the ISOT dataset.
It got 5/8 correct (small sample, so only indicative):
- 2 real news sentences were labeled Fake (not written in Reuters style)
- 1 false claim in a serious tone was labeled Real
- Confidence on these errors was low (0.51-0.67)

Conclusion: the model learned writing style and source patterns, not facts.
A classifier alone cannot verify claims. Phase 2 tries a transformer,
and Phase 3 adds evidence retrieval with an AI agent.
## Setup
pip install -r requirements.txt
python src/baseline.py
(Download Fake.csv and True.csv from Kaggle into the data/ folder.)

## Dataset
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset