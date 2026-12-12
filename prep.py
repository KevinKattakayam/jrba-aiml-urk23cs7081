# AI-assisted (ChatGPT), checked by me.
import pandas as pd
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# AI-assisted (ChatGPT), checked by me.
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (ChatGPT), checked by me.
def clean_customers(raw):
    df = raw.copy(deep=True)

    df = df.apply(lambda col: col.str.strip())

    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )

    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    df = df.drop_duplicates(
        subset=["customer_id"], keep="first"
    ).copy()

    tenure = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )

    valid = tenure.ge(1) & tenure.mod(1).eq(0)

    df = df.loc[valid].copy()
    df["tenure_months"] = tenure.loc[valid].astype(int)

    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]

    df[count_columns] = df[count_columns].astype(int)

    return df[raw.columns].reset_index(drop=True)

# AI-assisted (ChatGPT), checked by me.
def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


# AI-assisted (ChatGPT), checked by me.
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    out = Path("out")
    out.mkdir(exist_ok=True)

    clean.to_csv(out / "customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0], color="steelblue", rot=0
    )
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1], color="seagreen", rot=0
    )
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls in Last 3 Months")
    axes[1].set_ylabel("Churn Rate (%)")

    fig.tight_layout()
    fig.savefig(out / "eda.png", dpi=150)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())