import re
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# 1. Data load karo
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")
fake["label"] = 0   # 0 = fake
real["label"] = 1   # 1 = real

df = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)

# 2. Cleaning
def clean(text):
    text = str(text)
    # "WASHINGTON (Reuters) -" jaisa shuru hatao (leakage rokne ke liye)
    text = re.sub(r"^.{0,100}?\(reuters\)\s*-?\s*", "", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean)
df = df[df["clean_text"].str.len() > 20]
df = df.drop_duplicates(subset="clean_text")
print("Total articles:", len(df))
print(df["label"].value_counts())

# 3. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. Model
model = make_pipeline(
    TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000)
)
model.fit(X_train, y_train)

# 5. Evaluation
preds = model.predict(X_test)
print(classification_report(y_test, preds, target_names=["Fake", "Real"]))

ConfusionMatrixDisplay.from_predictions(y_test, preds, display_labels=["Fake", "Real"])
plt.title("Baseline: TF-IDF + Logistic Regression")
plt.savefig("eval/confusion_matrix.png")
plt.show()

# 6. Sab se important words
vec = model.named_steps["tfidfvectorizer"]
clf = model.named_steps["logisticregression"]
words = vec.get_feature_names_out()
coefs = clf.coef_[0]
print("Fake ki taraf:", [words[i] for i in coefs.argsort()[:15]])
print("Real ki taraf:", [words[i] for i in coefs.argsort()[-15:]])

# 7. Model save karo
joblib.dump(model, "models/baseline.joblib")