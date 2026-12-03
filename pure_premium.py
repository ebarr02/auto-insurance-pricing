import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance
from threadpoolctl import threadpool_limits

from Frequency import frequency_diagnostics, frequency_metrics, predict_frequency, select_frequency_model
from Severity import fit_severity, large_loss_summary, predict_severity, severity_metrics
from split import COUNT, LOSS, RATING_FACTORS, load_data, split_data
from visualize import save_dashboard

OUTPUT = Path(__file__).resolve().with_name("output")
TWEEDIE_POWERS = (1.5, 1.9)


def score_policies(policies, frequency_model, severity_models, tail):
    scored = predict_frequency(frequency_model, policies).join(
        predict_severity(severity_models, tail, policies)
    )
    for name in ["two_layer", "all_gamma"]:
        scored[f"{name}_pure_premium"] = scored["predicted_annual_frequency"] * scored[f"{name}_severity"]
        scored[f"{name}_expected_loss"] = scored[f"{name}_pure_premium"] * scored["Exposure"]
    prediction_columns = [
        "predicted_annual_frequency", "predicted_claims", "two_layer_severity", "all_gamma_severity",
        "two_layer_pure_premium", "all_gamma_pure_premium", "two_layer_expected_loss", "all_gamma_expected_loss",
    ]
    predictions = scored[prediction_columns]
    if not np.isfinite(predictions).all().all() or not predictions.gt(0).all().all():
        raise ValueError("Every policy must have positive, finite predictions.")
    return scored


def portfolio_metrics(scored, train):
    exposure = scored["Exposure"]
    flat_rate = train[LOSS].sum() / train["Exposure"].sum()
    actual_loss = float(scored[LOSS].sum())
    actual_rate = scored[LOSS] / exposure
    total_exposure = float(exposure.sum())
    report = {
        "policies": len(scored),
        "exposure": total_exposure,
        "actual_loss": actual_loss,
        "actual_per_exposure": actual_loss / total_exposure,
    }
    for name, rate in {
        "flat": np.full(len(scored), flat_rate),
        "two_layer": scored["two_layer_pure_premium"],
        "all_gamma": scored["all_gamma_pure_premium"],
    }.items():
        predicted_loss = float((rate * exposure).sum())
        report[name] = {
            "predicted_loss": predicted_loss,
            "predicted_per_exposure": predicted_loss / total_exposure,
            "actual_to_predicted": actual_loss / predicted_loss,
            "tweedie_deviance": {
                str(power): mean_tweedie_deviance(actual_rate, rate, sample_weight=exposure, power=power)
                for power in TWEEDIE_POWERS
            },
        }
    return report


def risk_deciles(risk):
    return pd.qcut(risk, 10, labels=False, duplicates="drop") + 1


def policy_calibration(scored, rank_by, observed, predictions):
    # Divide portfolio totals within each group by its total exposure.
    columns = [observed, *predictions, "Exposure"]
    groups = risk_deciles(scored[rank_by]).rename("decile")
    grouped = scored[columns].groupby(groups)
    totals = grouped.sum()
    rates = totals[[observed, *predictions]].div(totals["Exposure"], axis="index")
    return rates.assign(exposure=totals["Exposure"], policies=grouped.size()).reset_index()


def severity_calibration(claims, predicted):
    scored = predicted.assign(ClaimAmount=claims["ClaimAmount"])
    groups = risk_deciles(scored["two_layer_severity"]).rename("decile")
    grouped = scored.groupby(groups)
    return grouped.mean().assign(claims=grouped.size()).reset_index()


def rating_profiles(train, frequency_model, severity_models, tail):
    profile = {factor: train[factor].mode().iloc[0] for factor in RATING_FACTORS}
    reference = {"DrivAge": 45, "BonusMalus": 100}
    curves = {}
    for factor, base in reference.items():
        grid = pd.DataFrame(
            {**profile, factor: np.sort(train[factor].unique()), "Exposure": 1.0}
        )
        score = score_policies(grid, frequency_model, severity_models, tail)
        columns = ["predicted_annual_frequency", "two_layer_pure_premium"]
        base_predictions = score.loc[score[factor].eq(base), columns].iloc[0]
        relativities = score[columns].div(base_predictions)
        curves[factor] = relativities.assign(value=score[factor])
    return curves


def run(output):
    policies, claims, audit = load_data()
    train, test, train_claims, test_claims = split_data(policies, claims)
    print(f"Matched {len(claims):,} positive claim rows to {len(policies):,} policies.")
    print("Frequency selection on five training folds", flush=True)
    selected, frequency_model, cv = select_frequency_model(train)
    severity_models, tail = fit_severity(train_claims)
    predicted_claims = predict_severity(severity_models, tail, test_claims)
    scored = score_policies(test, frequency_model, severity_models, tail)

    report = {
        "data_audit": audit,
        "split": {"train_policies": len(train), "test_policies": len(test)},
        "selected_frequency": selected,
        "frequency_cv": cv,
        "frequency_diagnostics": frequency_diagnostics(frequency_model, train),
        "frequency_test": frequency_metrics(scored, train),
        "tail_model": tail,
        "large_losses": {
            "Training": large_loss_summary(train_claims, tail["threshold"]),
            "Held-out": large_loss_summary(test_claims, tail["threshold"]),
        },
        "severity_test": severity_metrics(test_claims, predicted_claims, tail["threshold"]),
        "portfolio_test": portfolio_metrics(scored, train),
    }
    calibration = {
        "frequency": policy_calibration(scored, "predicted_annual_frequency", COUNT, ["predicted_claims"]),
        "severity": severity_calibration(test_claims, predicted_claims),
        "premium": policy_calibration(
            scored, "two_layer_pure_premium", LOSS, ["two_layer_expected_loss", "all_gamma_expected_loss"]
        ),
    }
    report["calibration"] = {name: table.to_dict("records") for name, table in calibration.items()}

    output.mkdir(parents=True, exist_ok=True)
    save_dashboard(output / "pricing_dashboard.html", report, calibration,
                   rating_profiles(train, frequency_model, severity_models, tail), scored)
    (output / "model_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    score_columns = [
        "IDpol", "Exposure", COUNT, LOSS, "predicted_annual_frequency", "predicted_claims",
        "two_layer_severity", "all_gamma_severity", "two_layer_pure_premium", "all_gamma_pure_premium",
        "two_layer_expected_loss", "all_gamma_expected_loss",
    ]
    scored[score_columns].sort_values("IDpol").to_csv(
        output / "heldout_policy_scores.csv", index=False, float_format="%.8f"
    )
    print(f"Selected frequency: {selected}")
    print(f"Held-out actual loss: {report['portfolio_test']['actual_loss']:,.2f}")
    print(f"Two-layer expected loss: {report['portfolio_test']['two_layer']['predicted_loss']:,.2f}")
    print(f"All-Gamma expected loss: {report['portfolio_test']['all_gamma']['predicted_loss']:,.2f}")
    print(f"Results saved to {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and validate the auto insurance pricing models.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Directory for scores, metrics, and charts.")
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        run(args.output)
