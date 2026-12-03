import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_gamma_deviance

from split import RATING_FACTORS, load_data, split_data

SEV_FORMULA = "ClaimAmount ~ " + " + ".join(RATING_FACTORS)
TAIL_QUANTILE = 0.99


def fit_gamma(claims):
    model = smf.glm(
        formula=SEV_FORMULA,
        data=claims,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        missing="raise",
    ).fit()
    if not model.converged:
        raise RuntimeError("A Gamma severity fit did not converge.")
    return model


def fit_severity(train_claims):
    threshold = train_claims["ClaimAmount"].quantile(TAIL_QUANTILE)
    is_large = train_claims["ClaimAmount"] > threshold
    large = train_claims.loc[is_large, "ClaimAmount"]
    if large.empty:
        raise ValueError("The training claims have no observations above the large-loss threshold.")
    models = {
        "attritional": fit_gamma(train_claims.loc[~is_large]),
        "all_gamma": fit_gamma(train_claims),
    }
    tail = {
        "threshold": float(threshold),
        "probability": float(is_large.mean()),
        "mean": float(large.mean()),
    }
    return models, tail


def predict_severity(models, tail, data):
    attritional = models["attritional"].predict(data)
    # The tail is a separate conditional mean. The input policy need not have a claim.
    mixture = (1 - tail["probability"]) * attritional + tail["probability"] * tail["mean"]
    return pd.DataFrame({
        "attritional_severity": attritional,
        "two_layer_severity": mixture,
        "all_gamma_severity": models["all_gamma"].predict(data),
    }, index=data.index)


def severity_metrics(claims, predictions, threshold):
    actual = claims["ClaimAmount"]
    normal = actual <= threshold
    metrics = {
        "test_claims": len(claims),
        "actual_mean": float(actual.mean()),
        "attritional_gamma_deviance": mean_gamma_deviance(
            actual[normal], predictions.loc[normal, "attritional_severity"]
        ),
        "attritional_actual_mean": float(actual[normal].mean()),
        "attritional_predicted_mean": float(predictions.loc[normal, "attritional_severity"].mean()),
    }
    for name in ["two_layer", "all_gamma"]:
        predicted = predictions[f"{name}_severity"]
        metrics[name] = {
            "gamma_deviance": mean_gamma_deviance(actual, predicted),
            "predicted_mean": float(predicted.mean()),
            "actual_to_predicted": float(actual.sum() / predicted.sum()),
        }
    return metrics


def large_loss_summary(claims, threshold):
    amounts = claims["ClaimAmount"]
    large = amounts[amounts > threshold]
    return {
        "claims": len(amounts),
        "large_claims": len(large),
        "claim_share": float(len(large) / len(amounts)),
        "loss_share": float(large.sum() / amounts.sum()),
        "mean_large_loss": float(large.mean()) if len(large) else None,
        "largest_loss": float(amounts.max()),
    }


if __name__ == "__main__":
    _, _, train_claims, test_claims = split_data(*load_data()[:2])
    models, tail = fit_severity(train_claims)
    print("Training large-loss layer", tail)
    print("Held-out severity", severity_metrics(
        test_claims, predict_severity(models, tail, test_claims), tail["threshold"]
    ))
    print("Held-out large-loss concentration", large_loss_summary(test_claims, tail["threshold"]))
