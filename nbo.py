"""Next-Best-Offer engine for a retail bank.

raw extracts -> cleaning -> customer feature table built in SQL -> one propensity model
per product (logistic regression benchmark vs LightGBM) -> offer with the highest
expected value, subject to credit-risk rules -> offline evaluation of targeting
policies on the randomised campaign -> impact sizing on a 1M-customer book -> stress test.

Run: python data.py && python nbo.py      (writes outputs/)
"""
import sqlite3
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CODES, PRODUCTS, RAW, REF_DATE

OUT = Path(__file__).parent / "outputs"

# ---- business assumptions (INR); agree these with Finance before trusting any rupee figure ----
MARGIN = np.array([7_000, 12_000, 45_000, 2_000, 6_000, 9_000])  # net lifetime value of one sale, in PRODUCTS order
CONTACT_COST = 250   # fully loaded cost of one outbound call
BOOK = 1_000_000     # customers, for impact sizing
CRORE = 1e7
MONEY = ["income", "avg_spend", "avg_balance", "min_balance", "emi"]  # log-transformed for modelling

BLUE, GREY, INK, INK2, GRID = "#257de0", "#b3b3b3", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GREY,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "figure.dpi": 150})


# ---------------------------------------------------------------- 1. clean
def clean_customers(log):
    c = pd.read_csv(RAW / "customers.csv", dtype=str)
    n = len(c)
    c = c.drop_duplicates()
    assert c.customer_id.is_unique, "same customer_id with conflicting records"
    log.append(f"Removed {n - len(c):,} exact duplicate customer rows")

    c["income"] = pd.to_numeric(c.income.str.replace(",", ""), errors="coerce").where(lambda s: s > 0)
    c["age"] = pd.to_numeric(c.age).where(lambda s: s.between(18, 100))
    raw_occ = c.occupation.nunique()
    c["occupation"] = c.occupation.str.strip().str.lower()
    log.append(f"occupation: {raw_occ} spellings collapsed to {c.occupation.nunique()} categories")
    c["city_tier"] = c.city_tier.str.extract(r"(\d)", expand=False).astype(int)
    c["married"] = (c.marital_status == "M").astype(int)
    c["credit_score"] = pd.to_numeric(c.credit_score)
    c["no_bureau"] = c.credit_score.isna().astype(int)
    iso = pd.to_datetime(c.open_date, format="%Y-%m-%d", errors="coerce")
    log.append(f"open_date: {iso.isna().sum():,} dates in DD/MM/YYYY format re-parsed")
    opened = iso.fillna(pd.to_datetime(c.open_date, format="%d/%m/%Y", errors="coerce"))
    assert opened.notna().all()
    c["tenure_months"] = (REF_DATE - opened).dt.days // 30

    for col in ["income", "age"]:
        log.append(f"{col}: {c[col].isna().sum():,} missing or invalid values imputed with occupation median")
        c[col] = c[col].fillna(c.groupby("occupation")[col].transform("median"))
    log.append(f"credit_score: {c.no_bureau.sum():,} customers with no bureau record (flagged, score set to median)")
    c["credit_score"] = c.credit_score.fillna(c.credit_score.median())
    c[["dependents", "digital_active"]] = c[["dependents", "digital_active"]].astype(int)
    return c.drop(columns=["marital_status", "open_date"])


# ---------------------------------------------------------------- 2. feature table (SQL)
def build_table(cust):
    con = sqlite3.connect(":memory:")
    cust.to_sql("cust", con, index=False)
    for name in ["transactions", "accounts", "campaign_log"]:
        pd.read_csv(RAW / f"{name}.csv").to_sql(name, con, index=False)
    has = ",\n               ".join(f"MAX(product_code = '{c}') AS has_{p}" for c, p in zip(CODES, PRODUCTS))
    sql = f"""
    WITH txn AS (
        SELECT customer_id,
               AVG(debit_spend)       AS avg_spend,
               AVG(CASE WHEN month >= '2026-07' THEN debit_spend END)
                 / NULLIF(AVG(CASE WHEN month < '2026-07' THEN debit_spend END), 0) AS spend_trend,
               AVG(month_end_balance) AS avg_balance,
               MIN(month_end_balance) AS min_balance,
               AVG(n_txn)             AS avg_txn,
               SUM(salary_credit > 0) AS salary_months,
               MAX(emi_paid)          AS emi,
               COUNT(*)               AS active_months
        FROM transactions GROUP BY customer_id),
    holdings AS (
        SELECT customer_id,
               {has},
               COUNT(*) AS n_products
        FROM accounts GROUP BY customer_id)
    SELECT *, (response = 'Y') AS responded
    FROM cust
    LEFT JOIN txn      USING (customer_id)
    LEFT JOIN holdings USING (customer_id)
    LEFT JOIN campaign_log USING (customer_id)
    """
    df = pd.read_sql(sql, con)
    fill = [f"has_{p}" for p in PRODUCTS] + ["n_products", "avg_spend", "avg_balance", "min_balance",
                                              "avg_txn", "salary_months", "emi", "active_months"]
    df[fill] = df[fill].fillna(0)
    df["spend_trend"] = df.spend_trend.fillna(1)
    df["spend_to_income"] = df.avg_spend * 12 / df.income
    df["balance_to_income"] = df.avg_balance / df.income
    df["emi_to_income"] = df.emi * 12 / df.income
    df = pd.concat([df, pd.get_dummies(df.occupation, prefix="occ", dtype=int)], axis=1)
    df["is_test"] = np.random.default_rng(0).random(len(df)) < .3
    return df


def matrix(df, feats):
    X = df[feats].astype(float)
    X[MONEY] = np.log1p(X[MONEY].clip(lower=0))
    return X


# ---------------------------------------------------------------- 3. propensity models
def fit_models(df, feats):
    rows, models, gains, drivers = [], {}, {}, {}
    for p in PRODUCTS:
        d = df[df.product_offered == p]
        X, y, te = matrix(d, feats), d.responded.astype(int), d.is_test.to_numpy()
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[~te], y[~te])
        Xf, Xv, yf, yv = train_test_split(X[~te], y[~te], test_size=.2, random_state=0, stratify=y[~te])
        # depth-2 trees: thresholds and pairwise interactions only; deeper trees overfit ~1-2k buyers
        gbm = lgb.LGBMClassifier(n_estimators=5000, learning_rate=.03, max_depth=2, num_leaves=4,
                                 min_child_samples=300, subsample=.8, subsample_freq=1, colsample_bytree=.5,
                                 random_state=0, verbose=-1)
        gbm.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(200, verbose=False)])
        models[p] = gbm

        yt, p_lr, p_gbm = y[te].to_numpy(), lr.predict_proba(X[te])[:, 1], gbm.predict_proba(X[te])[:, 1]
        top = p_gbm >= np.quantile(p_gbm, .9)
        rows.append({"Product": p, "Offers (train / test)": f"{(~te).sum():,} / {te.sum():,}",
                     "Response rate": f"{y.mean():.1%}",
                     "AUC logistic": f"{roc_auc_score(yt, p_lr):.3f}",
                     "AUC LightGBM": f"{roc_auc_score(yt, p_gbm):.3f}",
                     "Top-decile lift": f"{yt[top].mean() / yt.mean():.1f}x",
                     "Brier": f"{brier_score_loss(yt, p_gbm):.4f}",
                     "Predicted vs actual rate": f"{p_gbm.mean():.1%} vs {yt.mean():.1%}"})
        gains[p] = np.cumsum(yt[np.argsort(-p_gbm)]) / yt.sum()
        shap = gbm.predict(X[te], pred_contrib=True)[:, :-1]  # LightGBM's native SHAP values
        drivers[p] = pd.Series(np.abs(shap).mean(0), index=feats).nlargest(6)[::-1]
    return models, pd.DataFrame(rows), gains, drivers


# ---------------------------------------------------------------- 4. next best offer
def recommend(df, models, feats):
    X = matrix(df, feats)
    P = np.column_stack([models[p].predict_proba(X)[:, 1] for p in PRODUCTS])
    eligible = np.column_stack([df[f"has_{p}"].to_numpy() == 0 for p in PRODUCTS])
    bureau_ok = df.no_bureau.to_numpy() == 0
    # credit-risk policy: no unsecured or mortgage offers without a bureau score
    eligible[:, PRODUCTS.index("home_loan")] &= bureau_ok & (df.credit_score >= 650).to_numpy() & (df.age <= 60).to_numpy()
    eligible[:, PRODUCTS.index("personal_loan")] &= bureau_ok & (df.credit_score >= 600).to_numpy()
    eligible[:, PRODUCTS.index("credit_card")] &= (df.income >= 250_000).to_numpy()
    EV = np.where(eligible, P * MARGIN - CONTACT_COST, -np.inf)
    best = EV.argmax(axis=1)
    best_ev = EV.max(axis=1)
    return P, eligible, best, best_ev


def reason_codes(df, models, feats, best, contact):
    """Top two features pushing each contacted customer towards their offer (for the RM script)."""
    reasons = np.full((len(df), 2), "", dtype=object)
    X = matrix(df, feats)
    for i, p in enumerate(PRODUCTS):
        rows = np.flatnonzero(contact & (best == i))
        if len(rows):
            shap = models[p].predict(X.iloc[rows], pred_contrib=True)[:, :-1]
            reasons[rows] = np.array(feats)[np.argsort(-shap, axis=1)[:, :2]]
    return reasons


# ---------------------------------------------------------------- 5. offline policy evaluation
def evaluate(df, P, eligible, best, best_ev):
    """Value each targeting policy on held-out customers of the randomised campaign.

    Inverse propensity scoring: the campaign offered one of the customer's n non-held
    products uniformly at random, so a logged offer that matches the policy's choice
    stands in for n customers. Unbiased without needing to know true response rates.
    """
    m = (df.is_test & df.product_offered.notna()).to_numpy()
    d = df[m]
    n_elig = (1 - d[[f"has_{p}" for p in PRODUCTS]]).sum(axis=1).to_numpy()
    offered = d.product_offered.map(PRODUCTS.index).to_numpy()
    sold = d.responded.to_numpy().astype(float)
    reward = sold * MARGIN[offered] - CONTACT_COST
    P, eligible, best, best_ev = P[m], eligible[m], best[m], best_ev[m]
    truth = pd.read_csv(RAW / "_true_propensity.csv", index_col="customer_id").loc[d.customer_id, PRODUCTS].to_numpy()
    i = np.arange(len(d))

    def value(choice):  # choice = product index, -1 = do not contact
        match = choice == offered
        oracle = np.where(choice >= 0, truth[i, choice] * MARGIN[choice] - CONTACT_COST, 0)
        return (choice >= 0).mean(), (match * sold * n_elig).mean(), (match * reward * n_elig).mean(), oracle.mean()

    not_held = (1 - d[[f"has_{p}" for p in PRODUCTS]]).to_numpy()
    random_oracle = ((truth * MARGIN * not_held).sum(1) / n_elig - CONTACT_COST).mean()
    any_elig = eligible.any(axis=1)
    policies = {
        "Random offer to everyone (current practice)": (1.0, sold.mean(), reward.mean(), random_oracle),
        "Push highest-margin eligible product": value(np.where(any_elig, np.where(eligible, MARGIN, -1).argmax(1), -1)),
        "Highest propensity product (ignores value)": value(np.where(any_elig, np.where(eligible, P, -1).argmax(1), -1)),
        "NBO: highest expected value, call if EV > 0": value(np.where(best_ev > 0, best, -1)),
        "NBO, capacity-capped: top 20% by EV": value(np.where(best_ev >= np.quantile(best_ev, .8), best, -1)),
    }
    c, s, v, o = policies["NBO: highest expected value, call if EV > 0"]
    assert abs(v - o) < .15 * o, f"offline estimate {v:.0f} disagrees with ground truth {o:.0f}"
    rows = [{"Policy": k, "Calls per 1M customers": f"{c * BOOK:,.0f}", "Products sold": f"{s * BOOK:,.0f}",
             "Net profit (INR cr)": round(v * BOOK / CRORE, 1), "Profit per call (INR)": f"{v / c:,.0f}",
             "Check: true profit (INR cr)": round(o * BOOK / CRORE, 1)} for k, (c, s, v, o) in policies.items()]

    # stress test on the model's own expectations; NBO decisions stay fixed at base assumptions
    contact = best_ev > 0
    nbo_rev = np.where(contact, P[i, best] * MARGIN[best], 0)
    rand_rev = (P * MARGIN * not_held).sum(1) / n_elig
    stress = []
    for name, (r, mg, cc) in {"Base case": (1, 1, 1), "Response rates -30%": (.7, 1, 1),
                              "Product margins -25%": (1, .75, 1), "Call cost doubles": (1, 1, 2),
                              "All three at once": (.7, .75, 2)}.items():
        nbo = (r * mg * nbo_rev - cc * CONTACT_COST * contact).mean() * BOOK / CRORE
        rnd = (r * mg * rand_rev - cc * CONTACT_COST).mean() * BOOK / CRORE
        stress.append({"Scenario": name, "NBO profit (INR cr)": round(nbo, 1),
                       "Random-offer profit (INR cr)": round(rnd, 1), "NBO advantage (INR cr)": round(nbo - rnd, 1)})
    breakeven = {"NBO": 1 - CONTACT_COST * contact.sum() / nbo_rev.sum(),
                 "Random offer": 1 - CONTACT_COST * len(d) / rand_rev.sum()}
    return pd.DataFrame(rows), pd.DataFrame(stress), breakeven


# ---------------------------------------------------------------- 6. charts + report
def charts(gains, drivers, policy):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, PRODUCTS):
        g = gains[p]
        x = np.arange(1, len(g) + 1) / len(g)
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        ax.plot(x, g, color=BLUE, lw=2)
        top20 = g[int(.2 * len(g)) - 1]
        ax.plot(.2, top20, "o", ms=6, color=BLUE, mec="white", mew=2)
        ax.annotate(f"top 20% called\n→ {top20:.0%} of buyers", (.2, top20), (.32, top20 - .22), color=INK, fontsize=8)
        ax.set_title(p.replace("_", " ").capitalize(), loc="left", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Share of customers called (ranked by model)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of buyers reached")
    fig.suptitle("Cumulative gains on held-out customers (dashed = random calling)", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gains.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, p in zip(axes.flat, PRODUCTS):
        s = drivers[p]
        ax.barh(s.index, s.values, color=BLUE, height=.6)
        ax.set_title(p.replace("_", " ").capitalize(), loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("Mean |SHAP| (log-odds)")
    fig.suptitle("What drives each product's propensity", x=.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "drivers.png")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    v = policy["Net profit (INR cr)"].to_numpy()
    colors = [BLUE if k.startswith("NBO") else GREY for k in policy.Policy]
    ax.barh(policy.Policy[::-1], v[::-1], color=colors[::-1], height=.6)
    for y, val in enumerate(v[::-1]):
        ax.text(val + v.max() * .01, y, f"₹{val:,.1f} cr", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, v.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Net campaign profit per 1M customers (INR crore, offline estimate)")
    ax.set_title("Same customers, different targeting rules", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "policy_value.png")
    plt.close("all")


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()])


def main():
    OUT.mkdir(exist_ok=True)
    log = []
    df = build_table(clean_customers(log))
    feats = [c for c in df.columns if c not in {"customer_id", "occupation", "campaign_id", "product_offered",
                                                 "response", "responded", "is_test"}]
    models, perf, gains, drivers = fit_models(df, feats)
    P, eligible, best, best_ev = recommend(df, models, feats)
    policy, stress, breakeven = evaluate(df, P, eligible, best, best_ev)
    charts(gains, drivers, policy)

    contact = best_ev > 0
    reasons = reason_codes(df, models, feats, best, contact)
    rec = pd.DataFrame({"customer_id": df.customer_id, "next_best_offer": np.array(PRODUCTS)[best],
                        "p_accept": P[np.arange(len(df)), best].round(4), "expected_value_inr": best_ev.round(0),
                        "reason_1": reasons[:, 0], "reason_2": reasons[:, 1]})[contact]
    rec.sort_values("expected_value_inr", ascending=False).to_csv(OUT / "call_list.csv", index=False)
    mix = (rec.groupby("next_best_offer")
              .agg(customers=("customer_id", "size"), avg_p_accept=("p_accept", "mean"), avg_ev_inr=("expected_value_inr", "mean"))
              .sort_values("customers", ascending=False).reset_index())
    mix["share"] = (mix.customers / mix.customers.sum()).map("{:.0%}".format)
    mix["avg_p_accept"] = mix.avg_p_accept.map("{:.1%}".format)
    mix["avg_ev_inr"] = mix.avg_ev_inr.map("{:,.0f}".format)

    profit = policy.set_index("Policy")["Net profit (INR cr)"]
    uplift = profit["NBO: highest expected value, call if EV > 0"] - profit["Random offer to everyone (current practice)"]
    report = f"""# NBO results (generated by nbo.py)

## Data quality log
{chr(10).join("- " + line for line in log)}

## Propensity models (held-out customers)
{md(perf)}

## Targeting policies compared (offline, inverse-propensity estimate scaled to 1M customers)
{md(policy)}

NBO vs current practice: **+INR {uplift:,.1f} crore** net profit per 1M customers
("Check" column uses the hidden true response rates; it should agree with the estimate).

## Stress test (decisions fixed at base assumptions, values from model probabilities)
{md(stress)}

Break-even: the NBO campaign stays profitable until response rates fall **{breakeven['NBO']:.0%}**;
calling everyone with a random offer breaks even after a **{breakeven['Random offer']:.0%}** fall.

## Who gets what (call list: {contact.sum():,} of {len(df):,} customers)
{md(mix)}
"""
    (OUT / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
