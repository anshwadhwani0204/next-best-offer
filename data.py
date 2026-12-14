"""Synthetic raw extracts for a mid-size retail bank (200k customers).

Writes data/raw/{customers,accounts,transactions,campaign_log}.csv. The files are
deliberately messy, like real client extracts: duplicate rows, incomes stored as
text, mixed category spellings, mixed date formats, missing bureau scores, bad ages.

The October campaign offered each customer ONE product chosen at random from the
products they did not already hold (a randomised test), which makes unbiased
offline evaluation of any targeting policy possible.

data/raw/_true_propensity.csv holds the hidden response probabilities. It is used
only to sanity-check the offline evaluation and to stress-test, never to train.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = ["credit_card", "personal_loan", "home_loan", "fixed_deposit", "mutual_fund", "term_insurance"]
CODES = ["CC", "PL", "HL", "FD", "MF", "TERM_INS"]  # how the core banking system names them
RAW = Path(__file__).parent / "data" / "raw"
REF_DATE = pd.Timestamp("2026-10-01")  # campaign month; all features come from before it
MONTHS = [f"2026-{m:02d}" for m in range(4, 10)]  # Apr-Sep transaction history
N = 200_000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main(seed=42):
    rng = np.random.default_rng(seed)
    ids = np.array([f"C{i:06d}" for i in range(1, N + 1)])

    # ---- latent customer profile ----
    age = rng.integers(21, 71, N)
    occ = np.where(age >= 60, "retired",
          np.where(age <= 24, rng.choice(["student", "salaried"], N, p=[.6, .4]),
                   rng.choice(["salaried", "self_employed"], N, p=[.7, .3])))
    tier = rng.choice([1, 2, 3], N, p=[.45, .35, .20])
    occ_shift = pd.Series(occ).map({"salaried": 0, "self_employed": .15, "retired": -.4, "student": -1.3}).to_numpy()
    income = np.exp(13.2 + .02 * (np.minimum(age, 50) - 30) + occ_shift
                    + .25 * (tier == 1) - .2 * (tier == 3) + rng.normal(0, .5, N))  # annual INR
    married = rng.random(N) < np.clip((age - 22) / 15, .05, .85)
    dependents = np.where(married, rng.choice([0, 1, 2, 3], N, p=[.25, .35, .3, .1]), 0)
    credit = np.clip(rng.normal(720, 70, N) + 25 * (occ == "salaried") - 40 * (occ == "student"), 300, 900).round()
    digital = rng.random(N) < np.clip(1.1 - age / 70, .1, .95)
    tenure = rng.integers(1, 241, N)  # months with the bank
    balance = np.exp(np.log(income) - 1.6 + .004 * tenure + .02 * np.maximum(age - 40, 0) + rng.normal(0, .7, N))
    spend_share = rng.beta(4, 6, N)  # share of monthly income spent through the bank

    z = lambda x: (x - x.mean()) / x.std()
    zi, zb, zs, cs = z(np.log(income)), z(np.log(balance)), z(spend_share), (credit - 720) / 70

    # ---- current holdings ----
    hold_base = [-.8, -2.2, -2.5, -1.2, -2.0, -1.8]
    held = np.column_stack([rng.random(N) < sigmoid(b + .5 * zi) for b in hold_base])
    held[age < 25, 2] = False  # no home loans for under-25s
    H = dict(zip(PRODUCTS, held.T))

    # ---- true response to an offer (hidden). Non-linear on purpose: thresholds + interactions ----
    young, sal, ret = age < 35, occ == "salaried", occ == "retired"
    logit = {
        "credit_card": -3.9 + 1.0 * young + .5 * sal + .6 * zs + .5 * digital + .4 * np.minimum(cs, 1) + .5 * young * digital,
        "personal_loan": -4.1 + .7 * ((age >= 26) & (age <= 50)) + .8 * (zb < -.5) + .4 * zs + .3 * cs + .6 * H["credit_card"],
        "home_loan": -6.0 + 1.1 * ((age >= 28) & (age <= 45)) + .7 * zi + .5 * married + .5 * cs + .4 * (tier == 1) + .5 * zi * (cs > 0),
        "fixed_deposit": -3.7 + 1.1 * (age >= 55) + .8 * zb - .4 * digital + .5 * ret,
        "mutual_fund": -4.2 + .6 * zi + .5 * zb + .9 * digital + .5 * ((age >= 25) & (age <= 45)) + .4 * H["fixed_deposit"],
        "term_insurance": -4.3 + .8 * (dependents > 0) + .4 * married + .9 * H["home_loan"] + .4 * ((age >= 30) & (age <= 50)),
    }
    true_p = np.column_stack([sigmoid(logit[p]) for p in PRODUCTS])

    # ---- October campaign: one random offer among products not held ----
    keys = rng.random((N, 6))
    keys[held] = -1
    in_campaign = (~held).any(axis=1)
    offer = keys.argmax(axis=1)
    responded = rng.random(N) < true_p[np.arange(N), offer]
    camp = pd.DataFrame({"customer_id": ids, "campaign_id": "CMP-2026-10",
                         "product_offered": np.array(PRODUCTS)[offer],
                         "response": np.where(responded, "Y", "N")})[in_campaign]

    # ---- monthly transactions (Apr-Sep) ----
    k = len(MONTHS)
    rep = lambda x: np.repeat(x, k)
    emi = income / 12 * (.15 * H["personal_loan"] + .30 * H["home_loan"])
    txn = pd.DataFrame({
        "customer_id": rep(ids),
        "month": np.tile(MONTHS, N),
        "debit_spend": (rep(income / 12 * spend_share) * rng.lognormal(0, .3, N * k)).round(),
        "n_txn": rng.poisson(rep(8 + 30 * digital + 10 * young)),
        "salary_credit": (rep(income / 12 * sal) * rng.normal(1, .02, N * k)).round(),
        "emi_paid": rep(emi).round(),
        "month_end_balance": (rep(balance) * rng.lognormal(0, .2, N * k)).round(),
    })
    txn = txn.sample(frac=.98, random_state=seed).sort_index()  # ~2% of months missing from the extract

    # ---- accounts: one row per product held, in system codes ----
    r, c = np.nonzero(held)
    acc = pd.DataFrame({"customer_id": ids[r], "product_code": np.array(CODES)[c]})

    # ---- customers master, made messy ----
    open_date = REF_DATE - pd.to_timedelta(tenure * 30, unit="D")
    cust = pd.DataFrame({
        "customer_id": ids,
        "age": age.astype(object),
        "occupation": occ.astype(object),
        "income": income.round().astype(int).astype(str),
        "city_tier": tier.astype(str),
        "marital_status": np.where(married, "M", "S"),
        "dependents": dependents,
        "credit_score": credit,
        "digital_active": digital.astype(int),
        "open_date": open_date.strftime("%Y-%m-%d"),
    })
    pick = lambda frac: rng.random(N) < frac
    m = pick(.25); cust.loc[m, "income"] = [f"{v:,}" for v in income[m].round().astype(int)]  # "1,234,567"
    m = pick(.02); cust.loc[m, "income"] = rng.choice(["NA", "", "0"], m.sum())
    m = pick(.15); cust.loc[m, "occupation"] = [rng.choice([o.upper(), o.title(), f" {o} "]) for o in occ[m]]
    m = pick(.30); cust.loc[m, "city_tier"] = [rng.choice([f"Tier {t}", f"T{t}"]) for t in tier[m]]
    cust.loc[pick(.001), "age"] = 999
    cust.loc[pick(.05 + .25 * (occ == "student")), "credit_score"] = np.nan  # new to credit
    m = pick(.10); cust.loc[m, "open_date"] = open_date[m].strftime("%d/%m/%Y")
    cust = pd.concat([cust, cust.sample(frac=.005, random_state=seed)]).sample(frac=1, random_state=seed)

    RAW.mkdir(parents=True, exist_ok=True)
    cust.to_csv(RAW / "customers.csv", index=False)
    acc.to_csv(RAW / "accounts.csv", index=False)
    txn.to_csv(RAW / "transactions.csv", index=False)
    camp.to_csv(RAW / "campaign_log.csv", index=False)
    pd.DataFrame(true_p, columns=PRODUCTS).assign(customer_id=ids).to_csv(RAW / "_true_propensity.csv", index=False)
    print(f"wrote {len(cust):,} customers, {len(acc):,} accounts, {len(txn):,} txn rows, {len(camp):,} offers "
          f"({camp.response.eq('Y').mean():.1%} responded) to {RAW}")


if __name__ == "__main__":
    main()
