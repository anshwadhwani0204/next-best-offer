# Next-Best-Offer engine for retail bank cross-sell

A retail bank calls its customers to sell them a second product, and today the product it pitches is effectively random. This project builds the analytics behind a **next-best-offer (NBO)** programme. For every customer it answers three questions: should we call them, what should we offer, and what is that call worth?

**Headline (offline estimate, scaled to a 1M-customer book):**

| | Current practice | NBO |
|---|---|---|
| Net campaign profit | ₹19.2 cr | **₹73.1 cr** (3.8x) |
| Profit per call | ₹192 | **₹769** |
| If call-centre capacity allows only 20% of the base | n/a | ₹43.6 cr (60% of the value from 21% of the calls) |

The data is synthetic, built to behave like a real bank extract, messy parts included (see [Data](#data)). No real customer data is used.

---

## 1. Framing the problem

"Increase cross-sell revenue" is too broad to model, so the first step is to write down what the bank earns from one campaign:

```
Net profit = Σ over customers called [ P(accept | customer, offer) × value of the product − cost of the call ]
```

That one line splits the problem into levers we can work on:

| Lever | Question | How it is answered here |
|---|---|---|
| **What to offer** | Which product is this customer most likely to take *and* worth the most? | Six propensity models, one per product, combined with product value |
| **Who to call** | Is the call worth more than it costs? | Call only if expected value > ₹250 call cost |
| **How many calls** | What if the call centre can't call everyone? | Rank customers by expected value and cut at capacity |
| **Constraints** | What must never happen? | Credit-risk rules: no loan offers without a bureau score, a 650+ score for home loans, 600+ for personal loans |

Products: credit card, personal loan, home loan, fixed deposit, mutual fund, term insurance.

## 2. Data

`data.py` generates four extracts for 200,000 customers, in the shape a bank's systems would deliver them:

| File | Grain | Contents |
|---|---|---|
| `customers.csv` | customer | age, occupation, income, city tier, marital status, dependents, bureau score, digital activity, account open date |
| `accounts.csv` | customer × product held | current holdings, in core-banking product codes (`CC`, `HL`, `TERM_INS`…) |
| `transactions.csv` | customer × month | 6 months of spend, transaction count, salary credits, EMIs, month-end balance |
| `campaign_log.csv` | customer | the product offered in the October campaign, and whether they bought |

**It is deliberately messy.** The cleaning step finds and fixes:

- 1,000 exact duplicate customer rows
- incomes stored as text (`"1,234,567"`, `"NA"`, `"0"`): 3,917 imputed with the occupation median
- 16 spellings of 4 occupations (`SALARIED`, `" salaried "`, `Salaried`…)
- city tier written three ways (`1`, `Tier 1`, `T1`)
- 19,979 account open dates in `DD/MM/YYYY` instead of ISO format
- impossible ages (999): 208 imputed
- 12,156 customers with no bureau score. These are kept, given a `no_bureau` flag, and barred from loan offers.
- ~2% of customer-months missing from the transaction extract

**The campaign was a randomised test.** Each customer was offered one product chosen at random from those they did not already hold. That one design choice is what makes it possible to estimate, before launch, how *any* targeting rule would have performed (see 5).

## 3. Approach

**Clean and merge (pandas + SQL).** Customer master cleaned in pandas. Transactions, holdings and the campaign log are then joined and aggregated in SQL (SQLite) into one row per customer with 31 features: average spend, spend trend (last 3 months vs first 3), minimum balance, salary regularity, EMI burden, spend-to-income and balance-to-income ratios, current holdings. All features come from the six months *before* the campaign, so nothing leaks from the outcome.

**Propensity models.** One model per product, trained on the customers who were offered that product, with 30% of customers held out for testing.

- *Benchmark:* logistic regression (standardised features, log-transformed money fields).
- *Champion:* LightGBM with depth-2 trees (thresholds and pairwise interactions only) and early stopping on a validation split. Deeper trees overfit, because each product has only ~450–1,400 buyers in the training data.
- Probabilities have to be *calibrated*, not just ranked correctly, because they get multiplied by rupee values. Predicted response rates match actual rates on the test set to within a percentage point.

**Next best offer.** For each customer and each eligible product:

```
EV = P(accept) × product lifetime value − call cost
```

Offer the product with the highest EV, and call only if that EV is positive. Lifetime values assumed: home loan ₹45,000, personal loan ₹12,000, term insurance ₹9,000, credit card ₹7,000, mutual fund ₹6,000, fixed deposit ₹2,000. Call cost: ₹250.

**Reason codes.** Every customer on the call list carries the two features that pushed their score up most (LightGBM's built-in SHAP values), so a relationship manager knows *why* the customer is being called.

**Offline policy evaluation.** Each rule is scored on held-out customers using inverse propensity scoring. Because the campaign offer was random, a customer whose actual offer matches what a rule *would* have offered stands in for all the customers like them. This gives an unbiased profit estimate for any targeting rule without running a new campaign. Since the data is synthetic, the hidden true response probabilities are available too, and the estimates land within 6% of the true values. The pipeline stops with an error if the NBO estimate drifts more than 15% from the truth.

## 4. Results

### The models find real signal

| Product | Response rate | AUC logistic | AUC LightGBM | Top-decile lift | Predicted vs actual |
|---|---|---|---|---|---|
| Credit card | 7.4% | 0.779 | 0.783 | 4.1x | 7.5% vs 7.0% |
| Personal loan | 4.9% | 0.662 | 0.672 | 2.6x | 5.0% vs 4.9% |
| Home loan | 1.7% | 0.803 | 0.816 | 4.6x | 1.6% vs 1.6% |
| Fixed deposit | 5.5% | 0.786 | 0.795 | 3.6x | 5.4% vs 6.1% |
| Mutual fund | 5.1% | 0.765 | 0.767 | 3.4x | 5.1% vs 5.1% |
| Term insurance | 4.2% | 0.651 | 0.665 | 2.1x | 4.1% vs 4.3% |

LightGBM beats logistic regression on every product, but only by 0.002–0.014 AUC. In a regulated setting where explainability matters more than the last point of AUC, logistic regression would be a defensible champion.

![Cumulative gains](outputs/gains.png)

The drivers the models found make business sense: spend intensity for credit cards, age and balances for fixed deposits, income and bureau score for home loans, dependents for term insurance.

![Drivers](outputs/drivers.png)

### Targeting rules compared on the same customers

| Rule | Calls per 1M | Products sold | Net profit | Profit per call |
|---|---|---|---|---|
| Random offer to everyone (current) | 1,000,000 | 46,270 | ₹19.2 cr | ₹192 |
| Push the highest-margin product each customer qualifies for | 999,750 | 26,471 | ₹41.7 cr | ₹418 |
| Offer the product they're most likely to buy | 999,750 | 106,385 | ₹47.1 cr | ₹471 |
| **NBO: highest expected value, call if EV > 0** | 950,594 | 82,132 | **₹73.1 cr** | ₹769 |
| **NBO, capacity-capped at top 20%** | 200,010 | 28,840 | **₹43.6 cr** | ₹2,181 |

![Policy value](outputs/policy_value.png)

### The business case survives stress

Decisions are held fixed at base assumptions while the world gets worse:

| Scenario | NBO profit | Random-offer profit |
|---|---|---|
| Base case | ₹73.1 cr | ₹20.1 cr |
| Response rates −30% | ₹44.1 cr | ₹6.6 cr |
| Product margins −25% | ₹48.9 cr | ₹8.9 cr |
| Call cost doubles | ₹49.3 cr | **−₹4.9 cr** |
| All three at once | ₹3.3 cr | **−₹26.3 cr** |

NBO stays profitable until response rates fall 75%. Calling everyone with a random offer starts losing money after a 45% fall.

### Sample of the call list (`outputs/call_list.csv`)

| customer | offer | P(accept) | expected value | why |
|---|---|---|---|---|
| C140023 | home loan | 40% | ₹17,768 | income, credit score |
| C058780 | credit card | 55% | ₹3,616 | spend-to-income, transaction count |
| C036574 | term insurance | 26% | ₹2,046 | EMI-to-income, dependents |
| C124491 | fixed deposit | 52% | ₹787 | age, minimum balance |

## 5. Recommendations

1. **Replace random offers with NBO.** It is worth about ₹54 crore more per million customers per campaign, from slightly fewer calls.
2. **If calls are capped, cut by expected value, not by propensity.** The top 20% of customers by EV deliver 60% of the full programme's profit, at ₹2,181 per call.
3. **Don't manage the campaign on conversion rate.** Offering everyone the product they're most likely to buy sells 30% *more* products than NBO but earns 36% *less*, because it chases easy sales like fixed deposits (₹2,000 each) and almost never offers a home loan (2% of offers).
4. **Don't push the flagship product at everyone.** Pushing home loans because they carry the highest margin earns 43% less than NBO. Most customers will never take a mortgage from a cold call.
5. **Roll out as a test, and keep testing.** Run NBO against current practice on a random 10% of the base for one cycle to confirm the uplift. Then keep 5% of offers random every cycle, because that random slice is what lets the bank re-train and re-evaluate without bias.

## 6. Limitations and next steps

- **Propensity is not uplift.** The model predicts who buys *when called*, not who buys *because* they were called. Some home-loan buyers would have walked into a branch anyway. Next step: hold back a no-call control group and model incremental response (uplift modelling).
- **Product values are assumptions.** The rupee figures move one-for-one with them. In a real engagement they come from Finance, net of expected credit losses for the loan products.
- **One offer, one channel, one month.** Extensions: choose the channel (call vs SMS vs app push, at different costs), limit contact frequency, and plan offers across months (credit card now, personal loan in six months).
- **Synthetic data.** The data was generated with known patterns, so the drivers are cleaner than real data would give. The pipeline (cleaning, SQL feature build, evaluation) is written to transfer to a real extract.

## Run it

```bash
pip install -r requirements.txt
python data.py   # writes data/raw/ (~100 MB, a few seconds)
python nbo.py    # writes outputs/ (about 15 s)
```

```
data.py        synthetic bank extracts, messy by design
nbo.py         clean → SQL features → models → NBO → evaluation → stress test → charts
outputs/
  summary.md     every table above, regenerated on each run
  gains.png, drivers.png, policy_value.png
  call_list.csv  190k customers to call, with offer, P(accept), EV and reason codes (git-ignored)
```

Python, pandas, SQL (SQLite), scikit-learn, LightGBM, matplotlib.
