import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(
        prep.load_raw("data/customers.csv")
    )


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

# AI-assisted (ChatGPT), checked by me.
def test_custom_threshold_boundary():
    assert ml_utils.apply_threshold(
        [0.29, 0.30, 0.31], 0.30
    ) == [0, 1, 1]

# AI-assisted (ChatGPT), checked by me.
def test_encode_labels_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


# AI-assisted (ChatGPT), checked by me.
def test_encode_labels_invalid():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

# AI-assisted (ChatGPT), checked by me.
def test_split_and_scale_training_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, s = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert a.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )

# AI-assisted (ChatGPT), checked by me.
def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(
        y_true, y_pred
    ) == (3, 1, 2, 2)


# AI-assisted (ChatGPT), checked by me.
def test_confusion_false_positive_and_negative():
    assert ml_utils.confusion_counts([0], [1]) == (0, 1, 0, 0)
    assert ml_utils.confusion_counts([1], [0]) == (0, 0, 1, 0)

# AI-assisted (ChatGPT), checked by me.
def test_precision_recall_no_predicted_positives():
    assert ml_utils.precision_recall(
        [1, 1, 0], [0, 0, 0]
    ) == (0.0, 0.0)


# AI-assisted (ChatGPT), checked by me.
def test_precision_recall_no_actual_positives():
    assert ml_utils.precision_recall(
        [0, 0, 0], [1, 0, 0]
    ) == (0.0, 0.0)


# AI-assisted (ChatGPT), checked by me.
def test_precision_recall_normal():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.precision_recall(
        y_true, y_pred
    ) == (0.667, 0.5)

# AI-assisted (ChatGPT), checked by me.
def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572


# AI-assisted (ChatGPT), checked by me.
def test_f1_both_zero():
    assert ml_utils.f1(0, 0) == 0.0


# AI-assisted (ChatGPT), checked by me.
def test_f1_one_zero():
    assert ml_utils.f1(0.8, 0) == 0.0
    assert ml_utils.f1(0, 0.8) == 0.0

# AI-assisted (ChatGPT), checked by me.
def test_clean_customers_input_unchanged():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy(deep=True)

    clean = prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, original)
    assert clean["customer_id"].is_unique
    assert clean["churned"].sum() == 158
    assert clean["avg_speed_mbps"].isna().sum() == 31


# AI-assisted (ChatGPT), checked by me.
def test_churn_rate_by_payment_mode(customers):
    result = prep.churn_rate_by(customers, "payment_mode")

    assert list(result.index) == ["AutoPay", "Cash", "UPI"]
    assert result.to_dict() == {
        "AutoPay": 15.9,
        "Cash": 37.9,
        "UPI": 23.8
    }


# AI-assisted (ChatGPT), checked by me.
def test_prep_cli(tmp_path, monkeypatch, capsys):
    from pathlib import Path

    source = Path("data/customers.csv").resolve()
    monkeypatch.chdir(tmp_path)

    assert prep.main([str(source)]) == 0

    output = capsys.readouterr()

    assert output.out.splitlines() == [
        "Raw rows: 621",
        "Clean rows: 600",
        "Churn rate: 26.3%",
        "Missing avg_speed_mbps: 31"
    ]

    assert (tmp_path / "out/customers_clean.csv").is_file()
    assert (tmp_path / "out/eda.png").is_file()

# AI-assisted (ChatGPT), checked by me.
def test_train_test_split(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    assert len(X_train) == 450
    assert len(X_test) == 150
    assert y_train.sum() == 118
    assert y_test.sum() == 40
    assert X_train.shape[1] == 8
    assert not set(X_train.index) & set(X_test.index)


# AI-assisted (ChatGPT), checked by me.
def test_group_report():
    result = train.group_report(
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
        ["B", "A", "A", "B", "B"]
    )

    assert list(result.index) == ["A", "B"]
    assert result.loc["A", "customers"] == 2
    assert result.loc["A", "actual_churn_pct"] == 0.0
    assert result.loc["A", "predicted_churn_pct"] == 50.0
    assert result.loc["A", "recall"] == 0.0
    assert result.loc["B", "recall"] == 0.667


# AI-assisted (ChatGPT), checked by me.
def test_pipeline_training_median(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    pipe = train.build_pipeline(
        train.LogisticRegression(max_iter=1000)
    )

    pipe.fit(X_train, y_train)

    preprocessor = pipe.named_steps["preprocessor"]
    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]

    index = train.NUMERIC.index("avg_speed_mbps")

    assert imputer.statistics_[index] == pytest.approx(
        X_train["avg_speed_mbps"].median()
    )

# AI-assisted (ChatGPT), checked by me.
def test_ticket_model_evaluation():
    df = pd.read_csv("data/tickets.csv")

    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)

    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963

    assert tickets.top_words(model, "billing") == [
        "bill", "for", "but", "payment", "month"
    ]


# AI-assisted (ChatGPT), checked by me.
def test_ticket_needs_human():
    df = pd.read_csv("data/tickets.csv")

    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    assert tickets.predict_ticket(model, "hello") == (
        "needs_human", 0.36
    )

    assert tickets.predict_ticket(model, "இணையம்") == (
        "needs_human", 0.28
    )


# AI-assisted (ChatGPT), checked by me.
def test_ticket_cli_no_arguments(capsys):
    assert tickets.main([]) == 1

    output = capsys.readouterr()

    assert output.out == ""
    assert output.err.strip() == 'Usage: python tickets.py "<ticket text>"'