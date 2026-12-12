# AI-assisted (ChatGPT), checked by me.
import re
import sys
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# AI-assisted (ChatGPT), checked by me.
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


# AI-assisted (ChatGPT), checked by me.
def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])

# AI-assisted (ChatGPT), checked by me.
def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "macro_f1": round(
            f1_score(y_test, pred, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test

# AI-assisted (ChatGPT), checked by me.
def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    words = tfidf.get_feature_names_out()
    index = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[index]

    ranked = sorted(
        zip(words, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [str(word) for word, score in ranked[:n]]

# AI-assisted (ChatGPT), checked by me.
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    index = probabilities.argmax()
    probability = float(probabilities[index])
    category = str(model.classes_[index])

    if probability < min_confidence:
        category = "needs_human"

    return category, round(probability, 2)

# AI-assisted (ChatGPT), checked by me.
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv

    if not args or not " ".join(args).strip():
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    text = " ".join(args)

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, text)

    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())