import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from Frequency import fit_frequency, predict_frequency
from Severity import predict_severity
from pure_premium import policy_calibration, score_policies
from split import COUNT, LOSS, load_data, split_data


class ConstantSeverity:
    def __init__(self, mean):
        self.mean = mean

    def predict(self, data):
        return pd.Series(self.mean, index=data.index)


class PricingTests(unittest.TestCase):
    def test_claims_and_losses_reconcile_by_policy_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "pricing.sqlite"
            with closing(sqlite3.connect(database)) as conn:
                conn.executescript("""
                    CREATE TABLE policies (IDpol, ClaimNb, Exposure, DrivAge, VehPower, VehAge,
                                           BonusMalus, VehBrand, VehGas, Area, Region, Density);
                    CREATE TABLE claims (IDpol, ClaimAmount);
                    INSERT INTO claims VALUES (1, 100), (1, 150), (2, 0), (2, -20), (12, 300);
                """)
                conn.executemany(
                    "INSERT INTO policies VALUES (?, ?, 1.0, 45, 8, 1, 70, 'B1', 'Regular', 'A', 'R11', 100)",
                    [(i, 3 if i == 1 else 1 if i == 2 else 0) for i in range(1, 11)],
                )
                conn.commit()
            policies, claims, audit = load_data(database)

        self.assertEqual(policies[COUNT].sum(), 2)
        self.assertEqual(policies[LOSS].sum(), 250)
        self.assertEqual(audit["unmatched_positive_rows"], 1)
        self.assertEqual(audit["unmatched_positive_amount"], 300)
        self.assertEqual(audit["policies_with_reported_claims_and_no_positive_rows"], 1)
        train, test, sev_train, sev_test = split_data(policies, claims)
        self.assertFalse(set(train["IDpol"]) & set(test["IDpol"]))
        self.assertEqual(sorted([len(sev_train), len(sev_test)]), [0, 2])
        self.assertEqual(train[LOSS].sum() + test[LOSS].sum(), 250)

    def test_exposure_offset_and_two_layer_scoring(self):
        training = pd.DataFrame({"Exposure": [1, 1, 0.5, 0.5], COUNT: [0, 2, 0, 1]})
        frequency = fit_frequency(training, f"{COUNT} ~ 1")
        policies = pd.DataFrame({"Exposure": [0.25, 1.0]}, index=[7, 4])
        models = {"attritional": ConstantSeverity(100), "all_gamma": ConstantSeverity(250)}
        tail = {"probability": 0.1, "mean": 1100}
        severity = predict_severity(models, tail, policies)
        scored = score_policies(policies, frequency, models, tail)
        np.testing.assert_allclose(severity["two_layer_severity"], [200, 200])
        np.testing.assert_allclose(scored["two_layer_pure_premium"], [200, 200])
        np.testing.assert_allclose(scored["two_layer_expected_loss"], [50, 200])
        np.testing.assert_allclose(scored["all_gamma_expected_loss"], [62.5, 250])
        offset_counts = frequency.predict(policies, offset=np.log(policies["Exposure"]))
        np.testing.assert_allclose(predict_frequency(frequency, policies)["predicted_claims"], offset_counts)

    def test_policy_calibration_reconciles_to_portfolio(self):
        scored = pd.DataFrame({
            LOSS: [0, 90] * 10,
            "expected_loss": [5, 40] * 10,
            "Exposure": [0.1, 0.8] * 10,
            "risk": np.arange(20),
        })
        calibration = policy_calibration(scored, "risk", LOSS, ["expected_loss"])
        self.assertEqual(len(calibration), 10)
        self.assertEqual(calibration["policies"].sum(), len(scored))
        self.assertAlmostEqual((calibration[LOSS] * calibration["exposure"]).sum(), scored[LOSS].sum())
        self.assertAlmostEqual(
            (calibration["expected_loss"] * calibration["exposure"]).sum(), scored["expected_loss"].sum()
        )


if __name__ == "__main__":
    unittest.main()
