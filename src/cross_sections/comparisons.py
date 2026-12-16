"""Regenerate Figures 9 and 15 from the same tables used by the full workflow."""

from plotting import TAB, model_lines, pd

PREDICTIONS = ["DL-LS", "DL-MV", "RF-LS", "RF-MV"]


def predicted(ten_features):
    rows = pd.read_csv(TAB / "prediction_benchmarks.csv")
    rows = rows[(rows["group"].eq(0) == ten_features) & rows.rule.eq("fixed")]
    column = "k" if ten_features else "group"
    domain = range(5, 51) if ten_features else range(1, 37)
    expected = {(m, i) for m in PREDICTIONS for i in domain}
    if (
        len(rows) != len(expected)
        or set(zip(rows.model, rows[column])) != expected
        or not rows.variant.eq("full_grid").all()
        or rows[["sr", "t_FF5"]].isna().any().any()
    ):
        raise ValueError("Incomplete or ambiguous prediction benchmarks")
    return rows[["model", column, "sr", "t_FF5"]].rename(columns={"group": "id"})


def figure9(trees):
    # The AP trace matches Figure 7 much more closely than Figure 6.
    order = trees[trees.model.eq("AP10")].sort_values(["sr", "id"]).id
    models = ["AP10", "V10", *PREDICTIONS]
    joint = pd.concat([trees[["model", "id", "sr", "t_FF5"]], predicted(False)], ignore_index=True)
    model_lines(
        "Figure9", [(joint, "sr", models, "Monthly SR"), (joint, "t_FF5", models, "FF5 alpha t")], order
    )


def figure15(trees):
    # The direct-K sensitivity experiment stays separate from the fixed-pool plot.
    models = ["public10", "tree40", "vtree10", "vtree40", *PREDICTIONS]
    joint = pd.concat([trees[["model", "k", "sr"]], predicted(True)], ignore_index=True)
    model_lines("Figure15", [(joint, "sr", models, "Monthly SR")], range(5, 51), "k")


if __name__ == "__main__":
    figure9(pd.read_csv(TAB / "cross_sections.csv"))
    figure15(pd.read_csv(TAB / "ten_feature_grid.csv"))
