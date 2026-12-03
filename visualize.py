import altair as alt
import numpy as np
import pandas as pd

OBSERVED = "Observed"
TWO_LAYER = "Two-layer model"
ALL_GAMMA = "All-claim Gamma"
TEAL = "#007F7B"
DARK = "#26354A"
PURPLE = "#8651A6"
WIDTH = 405
HEIGHT = 205


def comparison(table, fields, title, subtitle, y_title, x_title, number_format, volume):
    data = table.rename(columns=fields).melt(
        id_vars=["decile", volume], value_vars=list(fields.values()),
        var_name="series", value_name="value",
    )
    names = list(fields.values())
    colors = {OBSERVED: DARK, TWO_LAYER: TEAL, ALL_GAMMA: PURPLE, "Poisson GLM": TEAL}
    return alt.Chart(data, title=alt.Title(title, subtitle=subtitle)).mark_line(
        point=alt.OverlayMarkDef(size=52, filled=True), strokeWidth=2.4,
    ).encode(
        x=alt.X("decile:O", title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=number_format)),
        color=alt.Color(
            "series:N", title=None, sort=names,
            scale=alt.Scale(domain=names, range=[colors[name] for name in names]),
        ),
        strokeDash=alt.StrokeDash(
            "series:N", title=None, sort=names,
            scale=alt.Scale(domain=names, range=[[1, 0], [5, 3], [2, 2]][:len(names)]),
        ),
        tooltip=[
            alt.Tooltip("decile:O", title="Risk decile"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("value:Q", title=y_title, format=number_format),
            alt.Tooltip(f"{volume}:Q", title=volume.capitalize(), format=",.0f"),
        ],
    ).properties(width=WIDTH, height=HEIGHT)


def rating_effect(curve, title, x_title, reference, step):
    names = {"predicted_annual_frequency": "Claim frequency", "two_layer_pure_premium": "Pure premium"}
    data = curve.rename(columns=names).melt("value", var_name="series", value_name="relativity")
    line = alt.Chart(data).mark_line(strokeWidth=2.5, interpolate="step-after" if step else "linear").encode(
        x=alt.X("value:Q", title=x_title, scale=alt.Scale(zero=False)),
        y=alt.Y("relativity:Q", title="Relativity to reference", axis=alt.Axis(format=".2f"), scale=alt.Scale(zero=False)),
        color=alt.Color(
            "series:N", title=None, sort=list(names.values()),
            scale=alt.Scale(domain=list(names.values()), range=[TEAL, PURPLE]),
        ),
        strokeDash=alt.StrokeDash(
            "series:N", title=None, sort=list(names.values()),
            scale=alt.Scale(domain=list(names.values()), range=[[1, 0], [5, 3]]),
        ),
        tooltip=[
            alt.Tooltip("value:Q", title=x_title),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("relativity:Q", title="Relativity", format=".3f"),
        ],
    )
    reference_rule = alt.Chart(pd.DataFrame({"reference": [1]})).mark_rule(
        color="#8793A3", strokeDash=[3, 3]
    ).encode(y="reference:Q")
    return (reference_rule + line).properties(
        width=WIDTH, height=HEIGHT,
        title=alt.Title(title, subtitle=f"Other factors fixed at training modes. Reference = {reference}."),
    )


def tail_concentration(summary, threshold):
    data = pd.DataFrame([
        {"sample": sample, "measure": label, "share": values[key]}
        for sample, values in summary.items()
        for key, label in [("claim_share", "Share of claims"), ("loss_share", "Share of loss")]
    ])
    labels = ["Share of claims", "Share of loss"]
    base = alt.Chart(data, title=alt.Title(
        "Large-loss concentration", subtitle=f"Claims above the training threshold of {threshold:,.0f}",
    )).encode(
        x=alt.X("sample:N", title=None, sort=["Training", "Held-out"], axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("measure:N", sort=labels),
        y=alt.Y("share:Q", title="Share of cohort total", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, float(data["share"].max()) * 1.13])),
        tooltip=["sample:N", "measure:N", alt.Tooltip("share:Q", format=".1%")],
    )
    bars = base.mark_bar(size=42, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("measure:N", title=None, scale=alt.Scale(domain=labels, range=[TEAL, PURPLE])),
    )
    text = base.mark_text(dy=-9, color=DARK, fontWeight="bold").encode(text=alt.Text("share:Q", format=".1%"))
    return (bars + text).properties(width=WIDTH, height=HEIGHT)


def premium_distribution(scored):
    exposure = scored["Exposure"]
    premiums = scored["two_layer_pure_premium"]
    edges = np.geomspace(premiums.min(), premiums.max(), 26)
    counts, edges = np.histogram(premiums, bins=edges, weights=exposure)
    data = pd.DataFrame({"lower": edges[:-1], "upper": edges[1:], "share": counts / exposure.sum()})
    return alt.Chart(data, title=alt.Title(
        "Predicted pure premium distribution", subtitle="Two-layer model, weighted by exposure. Premium axis uses a log scale.",
    )).mark_bar(orient="vertical", color=TEAL, stroke="white", strokeWidth=0.6).encode(
        x=alt.X("lower:Q", title="Annual pure premium", scale=alt.Scale(type="log", nice=False),
                axis=alt.Axis(format=",.0f")),
        x2="upper:Q",
        y=alt.Y("share:Q", title="Share of exposure", axis=alt.Axis(format="%")),
        y2=alt.datum(0),
        tooltip=[
            alt.Tooltip("lower:Q", title="From", format=",.0f"),
            alt.Tooltip("upper:Q", title="To", format=",.0f"),
            alt.Tooltip("share:Q", title="Exposure share", format=".1%"),
        ],
    ).properties(width=WIDTH, height=HEIGHT)


def portfolio_comparison(report):
    data = pd.DataFrame([
        {"series": label, "amount": report[key]["predicted_per_exposure"]}
        for key, label in [("flat", "Flat training rate"), ("two_layer", TWO_LAYER), ("all_gamma", ALL_GAMMA)]
    ] + [{"series": OBSERVED, "amount": report["actual_per_exposure"]}])
    order = [OBSERVED, TWO_LAYER, ALL_GAMMA, "Flat training rate"]
    base = alt.Chart(data, title=alt.Title(
        "Portfolio calibration", subtitle="Totals divided by held-out exposure",
    )).encode(
        x=alt.X("amount:Q", title="Loss per exposure-year", scale=alt.Scale(domain=[0, data["amount"].max() * 1.20])),
        y=alt.Y("series:N", title=None, sort=order),
        tooltip=["series:N", alt.Tooltip("amount:Q", title="Loss per exposure-year", format=",.2f")],
    )
    bars = base.mark_bar(size=22, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        color=alt.Color("series:N", legend=None, scale=alt.Scale(domain=order, range=[DARK, TEAL, PURPLE, "#8793A3"])),
    )
    text = base.mark_text(align="left", dx=6, color=DARK, fontWeight="bold").encode(
        text=alt.Text("amount:Q", format=",.1f"),
    )
    return (bars + text).properties(width=WIDTH - 75, height=HEIGHT)


def dashboard(report, calibration, curves, scored):
    frequency = comparison(
        calibration["frequency"], {"PositiveClaimCount": OBSERVED, "predicted_claims": "Poisson GLM"},
        "Claim frequency calibration", "Policies ranked by predicted annual claim frequency",
        "Claims per exposure-year", "Frequency risk decile", ".3f", "policies",
    )
    severity = comparison(
        calibration["severity"], {"ClaimAmount": OBSERVED, "two_layer_severity": TWO_LAYER, "all_gamma_severity": ALL_GAMMA},
        "Claim severity calibration", "Positive claims ranked by two-layer severity",
        "Amount per claim", "Severity risk decile", ",.0f", "claims",
    )
    premium = comparison(
        calibration["premium"], {"ObservedLoss": OBSERVED, "two_layer_expected_loss": TWO_LAYER, "all_gamma_expected_loss": ALL_GAMMA},
        "Pure premium calibration", "Policies ranked by two-layer annual pure premium",
        "Loss per exposure-year", "Pure premium risk decile", ",.0f", "policies",
    )
    tail = tail_concentration(report["large_losses"], report["tail_model"]["threshold"])
    age = rating_effect(curves["DrivAge"], "Driver age effect", "Driver age", 45, "age" in report["selected_frequency"].lower())
    bonus = rating_effect(curves["BonusMalus"], "Bonus-malus effect", "Bonus-malus score", 100,
                          "bonus-malus bands" in report["selected_frequency"].lower())
    pairs = [
        (premium, portfolio_comparison(report["portfolio_test"])),
        (frequency, severity),
        (age, bonus),
        (tail, premium_distribution(scored)),
    ]
    rows = [alt.hconcat(*pair, spacing=32).resolve_scale(color="independent", strokeDash="independent") for pair in pairs]
    return alt.vconcat(*rows, spacing=31, title=alt.Title(
        "Auto insurance pricing",
        subtitle=[
            f"MODEL VALIDATION     /     {len(scored):,} HELD-OUT POLICIES",
            "Matched positive claim amounts · Annual rates use exposure-years · Amounts use database currency units",
        ],
        fontSize=30, subtitleFontSize=13, subtitlePadding=7, anchor="start", offset=24,
    )).configure(
        background="#F6F8FB", padding=24, font="Arial",
    ).configure_view(
        fill="white", strokeOpacity=0,
    ).configure_axis(
        labelColor=DARK, titleColor=DARK, gridColor="#E5EBF2", domain=False, tickColor="#D1D9E3",
        labelFontSize=11, titleFontSize=12, titlePadding=9,
    ).configure_title(
        color=DARK, anchor="start", fontSize=17, subtitleColor="#526176", subtitleFontSize=11, offset=12,
    ).configure_legend(
        orient="top", labelFontSize=11, labelColor=DARK, symbolStrokeWidth=2.5,
    )


def save_dashboard(path, report, calibration, curves, scored):
    dashboard(report, calibration, curves, scored).save(path, inline=True)
