import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from split import COUNT, RATING_FACTORS, load_data, split_data

FORMULA = f"{COUNT} ~ " + " + ".join(RATING_FACTORS)
# Fixed, interpretable groups with open-ended outer age bands.
AGE_BANDS = "C(pd.cut(DrivAge, bins=[-np.inf, 21, 26, 31, 41, 51, 71, np.inf]))"
BONUS_BANDS = "C(pd.cut(BonusMalus, bins=[-np.inf, 50, 75, 100, 125, np.inf]))"
AGE_FORMULA = FORMULA.replace("DrivAge", AGE_BANDS)
CANDIDATES = {
    "Linear reference": FORMULA,
    "Categorical vehicle power": FORMULA.replace("VehPower", "C(VehPower)"),
    "Driver age bands": AGE_FORMULA,
    "Driver age bands + categorical power": AGE_FORMULA.replace("VehPower", "C(VehPower)"),
    "Driver age + bonus-malus bands": AGE_FORMULA.replace("BonusMalus", BONUS_BANDS),
}


def fit_frequency(data, formula=FORMULA):
    # The response is a count and the fixed log-exposure offset makes exp(X beta)
    # the annual rate. Expected counts are the annual rate times exposure.
    model = smf.glm(
        formula=formula,
        data=data,
        family=sm.families.Poisson(),
        offset=np.log(data["Exposure"]),
        missing="raise",
    ).fit()
    if not model.converged:
        raise RuntimeError(f"Frequency fit did not converge: {formula}")
    return model


def predict_frequency(model, data):
    out = data.copy()
    out["predicted_annual_frequency"] = model.predict(out, offset=0.0)
    out["predicted_claims"] = out["predicted_annual_frequency"] * out["Exposure"]
    return out


def select_frequency_model(train, n_splits=5, seed=1):
    folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(train))
    results = []
    for name, formula in CANDIDATES.items():
        fold_deviance = []
        for fit_idx, val_idx in folds:
            fit_part = train.iloc[fit_idx]
            val_part = train.iloc[val_idx]
            model = fit_frequency(fit_part, formula)
            predicted = model.predict(val_part, offset=np.log(val_part["Exposure"]))
            fold_deviance.append(mean_poisson_deviance(val_part[COUNT], predicted))
        results.append({
            "model": name,
            "mean_deviance": float(np.mean(fold_deviance)),
            "fold_std": float(np.std(fold_deviance, ddof=1)),
            "fold_deviance": fold_deviance,
        })
        print(f"{name:38} CV deviance {results[-1]['mean_deviance']:.6f}", flush=True)
    selected = min(results, key=lambda row: row["mean_deviance"])["model"]
    return selected, fit_frequency(train, CANDIDATES[selected]), results


def frequency_diagnostics(model, train):
    fitted = model.fittedvalues
    return {
        "converged": bool(model.converged),
        "iterations": int(model.fit_history["iteration"]),
        "parameters": len(model.params),
        "pearson_chi2_per_df": float(model.pearson_chi2 / model.df_resid),
        "residual_deviance_per_df": float(model.deviance / model.df_resid),
        "observed_zero_share": float(train[COUNT].eq(0).mean()),
        "poisson_expected_zero_share": float(np.exp(-fitted).mean()),
    }


def frequency_metrics(scored, train):
    actual = scored[COUNT]
    expected = scored["predicted_claims"]
    flat_rate = train[COUNT].sum() / train["Exposure"].sum()
    return {
        "poisson_deviance": mean_poisson_deviance(actual, expected),
        "flat_poisson_deviance": mean_poisson_deviance(actual, flat_rate * scored["Exposure"]),
        "actual_count": int(actual.sum()),
        "predicted_count": float(expected.sum()),
        "actual_to_predicted": float(actual.sum() / expected.sum()),
    }


if __name__ == "__main__":
    train, test, _, _ = split_data(*load_data()[:2])
    with threadpool_limits(limits=2, user_api="blas"):
        selected, model, _ = select_frequency_model(train)
    print(f"Selected: {selected}")
    print(model.summary())
    print(frequency_diagnostics(model, train))
    print(frequency_metrics(predict_frequency(model, test), train))
