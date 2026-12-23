"""Grouping of the survey entries by channel state and ion (from the survey figure script of the manuscript)."""

SERIES = {"26IU": "Closed, no Ca$^{2\\!+}$", "26IW": "Closed, Ca$^{2\\!+}$ bound", "26IT": "Open, Ca$^{2\\!+}$ bound"}
BAD = {"8UXM"}                                 # impossible ion-oxygen distances in the deposited model


def group(row):
    ion = "ion" in row
    state = row["state"]
    if not ion:
        return 0 if state == "closed" else 1
    return 2 if state == "closed" else (4 if state == "open" else 3)
