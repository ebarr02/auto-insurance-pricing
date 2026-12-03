import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATABASE = Path(__file__).resolve().with_name("actuarial_pricing.db")
RATING_FACTORS = ["DrivAge", "VehPower", "VehAge", "BonusMalus", "VehBrand", "VehGas", "Area", "Region"]
COUNT = "PositiveClaimCount"
LOSS = "ObservedLoss"


def load_data(database=DATABASE):
    """Use matching positive-amount rows as the unit for both counts and severity."""
    with closing(sqlite3.connect(f"{Path(database).resolve().as_uri()}?mode=ro", uri=True)) as conn:
        policies = pd.read_sql_query(
            """
            SELECT IDpol, ClaimNb, Exposure, DrivAge, VehPower, VehAge,
                   BonusMalus, VehBrand, VehGas, Area, Region, Density
            FROM policies ORDER BY rowid
            """,
            conn,
        )
        claims = pd.read_sql_query(
            """
            SELECT c.IDpol, c.ClaimAmount, p.DrivAge, p.VehPower, p.VehAge,
                   p.BonusMalus, p.VehBrand, p.VehGas, p.Area, p.Region
            FROM claims AS c JOIN policies AS p ON c.IDpol = p.IDpol
            WHERE c.ClaimAmount > 0 ORDER BY c.rowid
            """,
            conn,
        )
        positive_source_count, positive_source_loss = conn.execute(
            "SELECT COUNT(*), SUM(ClaimAmount) FROM claims WHERE ClaimAmount > 0"
        ).fetchone()

    if policies["IDpol"].isna().any() or not policies["IDpol"].is_unique:
        raise ValueError("Policies must have unique, nonmissing IDs.")
    if not np.isfinite(policies["Exposure"]).all() or not policies["Exposure"].between(0, 1, inclusive="right").all():
        raise ValueError("Exposure must be in (0, 1].")
    if policies[RATING_FACTORS].isna().any().any() or not np.isfinite(claims["ClaimAmount"]).all():
        raise ValueError("Rating factors and matched positive claim amounts must be valid.")

    totals = claims.groupby("IDpol")["ClaimAmount"].agg(**{COUNT: "size", LOSS: "sum"})
    policies = policies.join(totals, on="IDpol")
    policies[COUNT] = policies[COUNT].fillna(0).astype(int)
    policies[LOSS] = policies[LOSS].fillna(0.0)
    if policies[COUNT].sum() != len(claims) or not np.isclose(policies[LOSS].sum(), claims["ClaimAmount"].sum()):
        raise ValueError("Policy targets do not reconcile to the matched claim rows.")

    audit = {
        "policies": len(policies),
        "reported_claims": int(policies["ClaimNb"].sum()),
        "source_positive_rows": positive_source_count,
        "matched_positive_rows": len(claims),
        "unmatched_positive_rows": positive_source_count - len(claims),
        "unmatched_positive_amount": float(positive_source_loss - claims["ClaimAmount"].sum()),
        "policies_with_reported_claims_and_no_positive_rows": int(
            ((policies["ClaimNb"] > 0) & (policies[COUNT] == 0)).sum()
        ),
        "policies_with_count_difference": int((policies["ClaimNb"] != policies[COUNT]).sum()),
    }
    return policies, claims, audit


def split_data(policies, claims):
    """Split by policy once, then assign every claim to its policy's partition."""
    train, test = train_test_split(policies, test_size=0.2, random_state=1)
    sev_train = claims[claims["IDpol"].isin(train["IDpol"])]
    sev_test = claims[claims["IDpol"].isin(test["IDpol"])]
    for policy_part, claim_part in [(train, sev_train), (test, sev_test)]:
        if policy_part[COUNT].sum() != len(claim_part) or not np.isclose(
            policy_part[LOSS].sum(), claim_part["ClaimAmount"].sum()
        ):
            raise ValueError("Policy and claim targets do not reconcile within the split.")
    return train, test, sev_train, sev_test
