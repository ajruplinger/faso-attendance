"""
FASO multi-semester attendance trends.

Reads one sign-in workbook per semester (same layout as faso_attendance.py: one tab per event,
columns Name | Year | Question | Wisc Email), links people across semesters by UW email, and asks:

  A. Semester overview: events, sign-ins, unique attendees, first-timers
  B. Who comes to GBMs, by class year, each semester
  C. GBM retention: of people at a GBM in one semester, how many come back to a GBM next semester
  D. Underclassmen -> upperclassmen: of people who came to GBMs as freshmen/sophomores and have since
     become juniors/seniors, how many still come to GBMs? How many still come to other FASO events
     but no longer to GBMs?
  E. First-timer return rate by class year and by semester
  F. How concentrated GBMs are: share of GBM sign-ins from "regulars" each semester

Usage (files must be named with the semester, e.g. "Fall 2023.xlsx", "Spring 2024.xlsx"):
  python faso_trends.py "Fall 2023.xlsx" "Spring 2024.xlsx" "Fall 2024.xlsx" ...
  python faso_trends.py data/*.xlsx

Needs faso_attendance.py in the same folder. Outputs go to output_trends/ (keep private).

Class year: the year people pick at sign-in is used when they signed in that semester. For semesters
they skipped, it's estimated from their earliest reported year (+1 each fall). Undergrads estimated
past Senior are treated as graduated and left out.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from faso_attendance import assign_member_ids, load_workbook

LEVEL = {"Freshman": 1, "Sophomore": 2, "Junior": 3, "Senior": 4, "Grad Student": 5}
GROUP = {1: "Underclass", 2: "Underclass", 3: "Upperclass", 4: "Upperclass", 5: "Grad"}
GROUPS = ["Underclass", "Upperclass", "Grad", "Unknown"]


def parse_semester(name: str):
    m = re.search(r"(fall|spring)\D*(\d{4})", name, re.I)          # "Fall 2023 ..."
    if m:
        season, year = m.group(1).title(), int(m.group(2))
    else:
        m = re.search(r"(\d{4})\D*(fall|spring)", name, re.I)      # "2023 Fall ..."
        if not m:
            sys.exit(f"Can't tell the semester from '{name}'. Name files like 'Fall 2023.xlsx'.")
        season, year = m.group(2).title(), int(m.group(1))
    term = year * 2 + (1 if season == "Fall" else 0)       # sortable: Fall 2023 < Spring 2024
    acad_year = year if season == "Fall" else year - 1      # Fall 2023 and Spring 2024 = same school year
    return f"{season} {year}", term, acad_year


def load_all(paths):
    sems = sorted((parse_semester(p.stem) + (p,) for p in paths), key=lambda t: t[1])
    frames, offset = [], 0
    for label, term, acad, p in sems:
        print(f"Reading {p.name} ({label}) ...")
        df = load_workbook(p)
        df["event_order"] += offset
        offset = int(df["event_order"].max())
        df["semester"], df["term"], df["acad_year"] = label, term, acad
        frames.append(df)
    att = assign_member_ids(pd.concat(frames, ignore_index=True))
    att["level"] = att["year"].map(LEVEL)
    return att, [s[0] for s in sems]


def member_semester_grid(att: pd.DataFrame, sems: list) -> pd.DataFrame:
    """One row per (member, semester), with events/GBMs attended and class year used."""
    info = att[["semester", "term", "acad_year"]].drop_duplicates()
    grid = (pd.MultiIndex.from_product([att["member_id"].unique(), sems], names=["member_id", "semester"])
            .to_frame(index=False).merge(info, on="semester"))

    known = att.dropna(subset=["level"]).sort_values("event_order")
    base = (known.groupby("member_id")[["level", "acad_year"]].first()
            .rename(columns={"level": "base_level", "acad_year": "base_acad"}))
    grid = grid.merge(base, left_on="member_id", right_index=True, how="left")
    grid["est_level"] = grid["base_level"] + (grid["acad_year"] - grid["base_acad"])
    grad = grid["base_level"] == 5
    grid.loc[grad, "est_level"] = 5
    grid.loc[~grad & ((grid["est_level"] < 1) | (grid["est_level"] > 4)), "est_level"] = float("nan")

    counts = (att.assign(is_gbm=att["event_type"] == "GBM")
              .groupby(["member_id", "semester"])
              .agg(events=("event_order", "size"), gbms=("is_gbm", "sum"), rep_level=("level", "max"))
              .reset_index())
    grid = grid.merge(counts, on=["member_id", "semester"], how="left")
    grid[["events", "gbms"]] = grid[["events", "gbms"]].fillna(0).astype(int)
    grid["level_used"] = grid["rep_level"].fillna(grid["est_level"])
    grid["group"] = grid["level_used"].map(GROUP).fillna("Unknown")
    return grid


def pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.0f}%"


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) < 2:
        sys.exit(__doc__)
    out = Path("output_trends")
    out.mkdir(exist_ok=True)

    att, sems = load_all(paths)
    grid = member_semester_grid(att, sems)
    first_order = att.groupby("member_id")["event_order"].min()
    last_order = att.groupby("member_id")["event_order"].max()

    # A. Overview
    a = (att.assign(first_timer=att["event_order"] == att["member_id"].map(first_order))
         .groupby("semester", sort=False)
         .agg(events=("event_order", "nunique"), sign_ins=("member_id", "size"),
              unique_attendees=("member_id", "nunique"), first_timers=("first_timer", "sum"))
         .reindex(sems))
    a.to_csv(out / "A_semester_overview.csv")

    # B. GBM attendees by class group
    b = (grid[grid["gbms"] > 0].pivot_table(index="semester", columns="group", values="member_id",
                                            aggfunc="count", fill_value=0)
         .reindex(index=sems, columns=[g for g in GROUPS if g in grid["group"].unique()], fill_value=0))
    b["Upperclass share"] = (b.get("Upperclass", 0) / b.sum(axis=1)).map(pct)
    b.to_csv(out / "B_gbm_attendees_by_class.csv")

    # C. GBM -> next-semester GBM retention by class group
    rows = []
    for s, nxt in zip(sems, sems[1:]):
        cur = grid[(grid["semester"] == s) & (grid["gbms"] > 0)].set_index("member_id")
        if s.startswith("Spring"):                       # spring seniors are graduating
            cur = cur[cur["level_used"] != 4]
        nxt_gbms = grid[grid["semester"] == nxt].set_index("member_id")["gbms"]
        back = nxt_gbms.reindex(cur.index).fillna(0) > 0
        for g, idx in cur.groupby("group").groups.items():
            rows.append({"from": s, "to": nxt, "group": g, "n": len(idx), "returned": int(back[idx].sum())})
    c = pd.DataFrame(rows)
    c.to_csv(out / "C_gbm_retention_by_transition.csv", index=False)
    c_pooled = c.groupby("group")[["n", "returned"]].sum().reindex(GROUPS).dropna().astype(int)
    c_pooled["rate"] = (c_pooled["returned"] / c_pooled["n"]).map(pct)

    # D. Came to GBMs as underclassmen -> still come as upperclassmen?
    under_gbm = grid[(grid["gbms"] > 0) & grid["level_used"].isin([1, 2])]["member_id"].unique()
    upper = grid[grid["member_id"].isin(under_gbm) & grid["level_used"].isin([3, 4])]
    d = upper.groupby("member_id")[["gbms", "events"]].sum()
    d_summary = {
        "came to GBMs as underclassmen, now upperclassmen (in data)": len(d),
        "still came to a GBM as upperclassmen": pct((d["gbms"] > 0).mean()) if len(d) else "n/a",
        "came to any FASO event as upperclassmen": pct((d["events"] > 0).mean()) if len(d) else "n/a",
        "came to other events but NO GBMs as upperclassmen": pct(((d["gbms"] == 0) & (d["events"] > 0)).mean()) if len(d) else "n/a",
        "stopped coming to anything": pct((d["events"] == 0).mean()) if len(d) else "n/a",
    }
    pd.Series(d_summary).to_csv(out / "D_underclass_to_upperclass.csv", header=["value"])

    # E. First-timer return rate (excluding people whose first event was the newest one)
    firsts = att.sort_values("event_order").groupby("member_id").first()
    firsts["returned"] = last_order.reindex(firsts.index) > firsts["event_order"]
    firsts = firsts[firsts["event_order"] < att["event_order"].max()]
    firsts["group"] = firsts["level"].map(GROUP).fillna("Unknown")
    e_group = firsts.groupby("group")["returned"].agg(n="size", rate="mean").reindex(GROUPS).dropna()
    e_group["n"] = e_group["n"].astype(int)
    e_sem = firsts.groupby("semester")["returned"].agg(n="size", rate="mean").reindex(sems).dropna()
    for t in (e_group, e_sem):
        t["rate"] = t["rate"].map(pct)
    e_group.to_csv(out / "E_first_timer_return_by_class.csv")
    e_sem.to_csv(out / "E_first_timer_return_by_semester.csv")

    # F. Concentration: regulars = came to at least half of that semester's GBMs (and 2+)
    gbm_att = att[att["event_type"] == "GBM"]
    f_rows = []
    for s in sems:
        sg = gbm_att[gbm_att["semester"] == s]
        n_gbms = sg["event_order"].nunique()
        if n_gbms == 0:
            continue
        per = sg.groupby("member_id").size()
        regulars = per[(per >= max(2, n_gbms / 2))]
        reg_groups = grid[(grid["semester"] == s) & grid["member_id"].isin(regulars.index)]["group"]
        f_rows.append({"semester": s, "gbms": n_gbms, "gbm_attendees": len(per),
                       "regulars": len(regulars),
                       "share_of_gbm_sign_ins_from_regulars": pct(regulars.sum() / per.sum()),
                       "regulars_upperclass_share": pct((reg_groups == "Upperclass").mean()) if len(reg_groups) else "n/a"})
    f = pd.DataFrame(f_rows)
    f.to_csv(out / "F_gbm_concentration.csv", index=False)

    plot_b(b, out / "gbm_by_class.png")

    # Report
    def show(title, df):
        print(f"\n=== {title} ===")
        print(df.to_string() if hasattr(df, "to_string") else df)

    show("A. Semester overview", a)
    show("B. GBM attendees by class year", b)
    show("C. GBM retention to next semester (pooled across all semesters)", c_pooled)
    show("D. Came to GBMs as underclassmen -> as upperclassmen", pd.Series(d_summary))
    show("E. First-timers who came back, by class year at first event", e_group)
    show("E. First-timers who came back, by semester", e_sem)
    show("F. GBM concentration (regulars = at half or more of that semester's GBMs)", f.set_index("semester"))
    print(f"\nWrote CSVs and gbm_by_class.png to {out}/")


def plot_b(b: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in ["Underclass", "Upperclass", "Grad"] if c in b.columns]
    colors = {"Underclass": "#2E6F9E", "Upperclass": "#D9822B", "Grad": "#7A7A7A"}
    fig, ax = plt.subplots(figsize=(max(6, len(b) * 0.9), 4))
    for c in cols:
        ax.plot(b.index, b[c], marker="o", label=c, color=colors[c])
    ax.set_ylabel("Unique GBM attendees")
    ax.set_title("Who comes to GBMs, by semester")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()