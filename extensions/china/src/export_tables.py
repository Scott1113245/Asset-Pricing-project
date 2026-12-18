"""Only copy explicitly named aggregate outputs to the private rebuild directory."""

from prepare import OUT
import shutil


def export():
    for section, items in {
        "tables": "table cross robust intervals periods expanded expanded_ci omit_year",
        "diagnostics": "nodes holdings params coverage weights",
    }.items():
        target = OUT / "results" / section
        target.mkdir(parents=True, exist_ok=True)
        for item in items.split():
            shutil.copyfile(OUT / (item + ".csv"), target / (item + ".csv"))


if __name__ == "__main__":
    export()
