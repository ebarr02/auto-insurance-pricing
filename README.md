# Auto insurance frequency–severity pricing

An interpretable loss-cost model for French motor third-party liability. It estimates the expected loss per exposure-year and the expected loss over each policy's observed exposure. Amounts use the database's currency units. The input is the bundled SQLite copy of the OpenML policy and claim data. [freMTPL2freq](https://www.openml.org/search?type=data&id=41214) · [freMTPL2sev](https://www.openml.org/search?type=data&id=41215)

## Reproduce the results

From the project directory, with `actuarial_pricing.db` present:

```sh
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python pure_premium.py
```

If the virtual environment is already set up, activate it and start with the test command. Model fitting reads SQLite in read-only mode. `Frequency.py` and `Severity.py` can also run separately. The saved run used Python 3.14.7, statsmodels 0.15.0, scikit-learn 1.9.1, and Altair 6.3.0.

- [Pricing dashboard](output/pricing_dashboard.html) contains eight interactive Altair charts in a self-contained HTML file.
- [Model results](output/model_results.json) contains fold scores, diagnostics, held-out metrics, and decile tables.
- [Policy scores](output/heldout_policy_scores.csv) contains held-out predictions for both severity approaches, plus exposure and observed outcomes.

## Data and methodology

**Claim definition.** Each positive claim-amount row with a matching policy ID counts once. Policy loss is the sum of those same rows. Policies with no matched positive rows contribute exposure and zero modeled events. Of 26,639 positive source rows, 26,444 match one of the 678,013 policies and 195 are unmatched. There are 9,116 policies with a positive reported `ClaimNb` and no matching positive amount. The data do not establish why these amounts are absent. The target measures loss recorded in the matched data. Counts and amounts reconcile to the modeled rows in both partitions.

**Validation design.** The existing seeded 80/20 holdout splits policies once (542,410 train and 135,603 holdout). All claims stay with their policy. Five-fold frequency cross-validation and both severity fits use training data only, including the large-loss threshold and tail estimates. The held-out comparison evaluates both prespecified severity approaches with the same frequency model.

**Frequency.** The Poisson GLM models the positive-row count with a fixed log-exposure offset: `log(expected count) = log(exposure) + Xβ`. The factors are driver age, vehicle power and age, bonus-malus, vehicle brand, fuel, area, and region. Cross-validation compares linear numeric effects with alternatives that group driver age and bonus-malus or treat vehicle power as categorical. The lowest mean validation Poisson deviance determines the final formula.

**Severity.** A log-link Gamma GLM provides the mean for claims at or below the training 99th percentile. Above that split, a pooled probability and average amount provide a simple large-loss estimate. Conditional severity is `(1 − tail probability) × attritional mean + tail probability × tail mean`. The all-claim Gamma GLM uses the same rating factors and all positive training claims. Both predict expected severity using the rating factors alone.

**Pure premium.** Annual frequency multiplied by conditional severity gives expected loss per exposure-year. Multiplying by exposure gives policy expected loss. Frequency uses Poisson deviance on counts and severity uses Gamma deviance on positive amounts. Pure premium uses exposure-weighted Tweedie deviance on annualized policy loss at fixed powers 1.5 and 1.9. Frequency and premium decile rates are sums divided by total exposure. Severity deciles compare means per claim. The flat baselines use training claims or training losses divided by training exposure. [Scikit-learn insurance model example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html)

## Held-out results

**Frequency.** The driver-age and bonus-malus bands won cross-validation (mean deviance **0.242609** versus **0.243492** for the linear reference). Categorical vehicle power added little. On the holdout the selected model improved count deviance by **4.49%** (0.240111 versus 0.251394 for the flat rate) and predicted **5,304** positive claim rows versus **5,246** observed (98.9% actual-to-predicted). The fit converged. Training Pearson chi-square / residual degrees of freedom was **1.80**, consistent with count overdispersion, while observed and Poisson-expected zero shares were 96.31% and 96.23%.

**Severity.** The training threshold was **16,947.26**. The 212 training claims above it represented 1.00% of claims and **39.6%** of loss. On the holdout, 49 claims exceeded the same threshold and represented **29.5%** of loss. Average large losses were **92,875** in training and **61,581** in the holdout.

| Severity on 5,246 positive claims | Gamma deviance ↓ | Mean predicted | Actual / predicted |
| --- | ---: | ---: | ---: |
| Two-layer | **1.5044** | 2,341.23 | 83.2% |
| All-claim Gamma | 1.5378 | 2,266.93 | **85.9%** |

The observed mean was **1,947.92**. The two-layer model improved deviance, while the all-claim Gamma was closer on the overall mean.

**Pure premium.** Held-out observed loss was **10.219 million**, or **142.64 per exposure-year**.

| Portfolio model | Expected loss (millions) | Loss per exposure-year | Actual / predicted | Tweedie 1.5 ↓ | Tweedie 1.9 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat training rate | 12.416 | 173.31 | 82.3% | 80.1494 | 34.3642 |
| Frequency × two-layer | 12.430 | 173.50 | 82.2% | **75.9416** | **33.7912** |
| Frequency × all-claim Gamma | 12.131 | 169.34 | **84.2%** | 76.4730 | 33.8582 |

The two-layer score separated risk. Observed loss per exposure-year rose from **32.73** in the lowest predicted-risk decile to **380.68** in the highest, with uneven calibration between deciles. Both models overpredicted portfolio loss. Frequency was close in aggregate, while severity was materially overpredicted. The lower average large loss in the holdout helps explain the difference.

## Assumptions and limitations

- The product model uses a common expected amount per positive-claim row for a given rating profile. The tail probability and mean are pooled across profiles because only 212 training claims exceed the threshold. A few extreme amounts can materially change both estimates.
- Frequency assumes exposure scales expected counts proportionally. The dispersion diagnostic limits the use of standard Poisson inference. The rating charts show modeled associations with other factors fixed.
- The random policy holdout measures performance within this data extract. It offers no out-of-time validation. The model uses recorded amounts without claims development, trend, expense, profit, or capital adjustments. Pure premium is a loss-cost estimate.
