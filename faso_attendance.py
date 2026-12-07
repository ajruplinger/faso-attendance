"""
FASO attendance pipeline.

Reads the master sign-in workbook (one tab per event, columns: Name | Year | Question | Wisc Email),
merges every tab into one table, deduplicates people by UW email, and writes:

  output/attendance.csv     one row per sign-in (event, order, name, year, email)
  output/roster.csv         one row per member: first/last event, events attended, event types
  output/event_summary.csv  one row per event: attendees, first-timers, returning members
  output/attendance.png     chart of attendance per event (new vs. returning)

and prints the headline numbers for the résumé bullet.

Usage:
  1. In Google Sheets: File > Download > Microsoft Excel (.xlsx). This keeps every tab.
  2. Put the tabs in chronological order (oldest left, newest right) before downloading;
     the script uses tab order as event order.
  3. python faso_attendance.py "FASO Sign-ins.xlsx"

Keep the .xlsx and the output folder private: they hold members' names and emails.
Don't commit them to GitHub (see .gitignore).
"""

import re
import sys
from pathlib import Path

import pandas as pd

# Tab-name keywords -> event type. Checked in order; first match wins. Edit to fit your tabs.
EVENT_TYPES = [
    ("gbm", "GBM"),
    ("general body", "GBM"),
    ("magkasama", "Magkasama"),
    ("sofa", "SOFA"),
]

YEAR_ORDER = ["Freshman", "Sophomore", "Junior", "Senior", "Grad Student"]

# Common typos in the domain part of wisc emails.
DOMAIN_FIXES = {
    "wisc.ed": "wisc.edu",
    "wisc.edu.": "wisc.edu",
    "wisc.eud": "wisc.edu",
    "wsic.edu": "wisc.edu",
    "wisc.com": "wisc.edu",
    "wisce.edu": "wisc.edu",
}


def event_type(tab_name: str) -> str:
    low = tab_name.lower()
    for key, label in EVENT_TYPES:
        if key in low:
            return label
    return "Other"


def clean_email(raw) -> str:
    """Lowercase, trim, fix common domain typos; a bare NetID becomes netid@wisc.edu."""
    if pd.isna(raw):
        return ""
    email = re.sub(r"\s+", "", str(raw)).lower().strip(".,;")
    if not email:
        return ""
    if "@" not in email:
        return f"{email}@wisc.edu" if re.fullmatch(r"[a-z0-9._-]+", email) else ""
    local, _, domain = email.partition("@")
    domain = DOMAIN_FIXES.get(domain, domain)
    return f"{local}@{domain}"


def clean_name(raw) -> str:
    if pd.isna(raw):
        return ""
    return " ".join(str(raw).split()).title()


def load_workbook(path: Path) -> pd.DataFrame:
    tabs = pd.read_excel(path, sheet_name=None, dtype=str)  # dict: tab name -> DataFrame, in tab order
    frames = []
    for order, (tab, df) in enumerate(tabs.items(), start=1):
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "name" not in df.columns or not any("email" in c for c in df.columns):
            print(f"  skipping tab '{tab}': no Name / Email columns")
            continue
        email_col = next(c for c in df.columns if "email" in c)
        out = pd.DataFrame({
            "event": tab.strip(),
            "event_order": order,
            "event_type": event_type(tab),
            "name": df["name"].map(clean_name),
            "year": df["year"].fillna("").str.strip() if "year" in df.columns else "",
            "email": df[email_col].map(clean_email),
        })
        frames.append(out[(out["name"] != "") | (out["email"] != "")])
    if not frames:
        sys.exit("No usable tabs found.")
    return pd.concat(frames, ignore_index=True)


def assign_member_ids(att: pd.DataFrame) -> pd.DataFrame:
    """Use email as the ID. Rows with no usable email borrow the email of a same-named person,
    otherwise fall back to the name itself."""
    name_to_email = (att[att["email"] != ""]
                     .groupby("name")["email"].agg(lambda s: s.mode().iat[0]))
    att = att.copy()
    att["member_id"] = att["email"]
    missing = att["member_id"] == ""
    att.loc[missing, "member_id"] = att.loc[missing, "name"].map(name_to_email)
    still = att["member_id"].isna() | (att["member_id"] == "")
    att.loc[still, "member_id"] = "name:" + att.loc[still, "name"].str.lower()
    # Two sign-ins by the same person at one event count once.
    return att.drop_duplicates(["event_order", "member_id"])


def build_roster(att: pd.DataFrame) -> pd.DataFrame:
    events = att[["event_order", "event"]].drop_duplicates().set_index("event_order")["event"]
    g = att.sort_values("event_order").groupby("member_id")
    roster = pd.DataFrame({
        "name": g["name"].agg(lambda s: s[s != ""].iloc[-1] if (s != "").any() else ""),
        "email": g["email"].agg(lambda s: s[s != ""].iloc[-1] if (s != "").any() else ""),
        "latest_year": g["year"].agg(lambda s: s[s != ""].iloc[-1] if (s != "").any() else ""),
        "events_attended": g.size(),
        "first_event": g["event_order"].min().map(events),
        "last_event": g["event_order"].max().map(events),
        "event_types": g["event_type"].agg(lambda s: ", ".join(sorted(set(s)))),
    })
    return roster.sort_values(["events_attended", "name"], ascending=[False, True]).reset_index(drop=True)


def build_event_summary(att: pd.DataFrame) -> pd.DataFrame:
    first_seen = att.groupby("member_id")["event_order"].min()
    att = att.assign(first_timer=att["member_id"].map(first_seen) == att["event_order"])
    summary = (att.groupby(["event_order", "event", "event_type"])
               .agg(attendees=("member_id", "size"),
                    first_timers=("first_timer", "sum"))
               .reset_index())
    summary["returning"] = summary["attendees"] - summary["first_timers"]

    # Of the people whose first event was this one, how many came to any later event?
    last_seen = att.groupby("member_id")["event_order"].max()
    came_back = (last_seen > first_seen).rename("came_back")
    cohort = pd.concat([first_seen.rename("first"), came_back], axis=1)
    rate = cohort.groupby("first")["came_back"].mean()
    summary["first_timers_who_returned_%"] = (summary["event_order"].map(rate) * 100).round(1)
    return summary


def plot(summary: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, len(summary) * 0.6), 4))
    x = range(len(summary))
    ax.bar(x, summary["returning"], label="Returning", color="#2E6F9E")
    ax.bar(x, summary["first_timers"], bottom=summary["returning"], label="First-timers", color="#9CC3E0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["event"], rotation=45, ha="right")
    ax.set_ylabel("Attendees")
    ax.set_title("FASO attendance by event")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out_dir = src.parent / "output"
    out_dir.mkdir(exist_ok=True)

    print(f"Reading {src.name} ...")
    att = assign_member_ids(load_workbook(src))
    roster = build_roster(att)
    summary = build_event_summary(att)

    att.drop(columns="member_id").to_csv(out_dir / "attendance.csv", index=False)
    roster.to_csv(out_dir / "roster.csv", index=False)
    summary.to_csv(out_dir / "event_summary.csv", index=False)
    plot(summary, out_dir / "attendance.png")

    # Headline numbers. Exclude the newest event from the return rate: its first-timers
    # haven't had a chance to come back yet.
    last = att["event_order"].max()
    first_seen = att.groupby("member_id")["event_order"].min()
    last_seen = att.groupby("member_id")["event_order"].max()
    eligible = first_seen[first_seen < last]
    return_rate = (last_seen[eligible.index] > eligible).mean() * 100 if len(eligible) else float("nan")
    no_email = (roster["email"] == "").sum()

    print("\n=== FASO attendance ===")
    print(f"Events:                 {summary.shape[0]}")
    print(f"Total sign-ins:         {len(att)}")
    print(f"Unique members:         {len(roster)}" + (f"  ({no_email} without a usable email)" if no_email else ""))
    print(f"Came to 2+ events:      {(roster['events_attended'] >= 2).sum()}")
    print(f"First-timers who returned (excl. newest event): {return_rate:.0f}%")
    print("\nAttendance by event type:")
    print(summary.groupby("event_type")["attendees"].agg(["count", "mean", "sum"])
          .rename(columns={"count": "events", "mean": "avg attendees", "sum": "total sign-ins"})
          .round(1).to_string())
    years = roster["latest_year"].replace("", "Unknown")
    print("\nMembers by year:")
    print(years.value_counts().reindex(YEAR_ORDER + ["Unknown"]).dropna().astype(int).to_string())
    print(f"\nWrote {out_dir}/attendance.csv, roster.csv, event_summary.csv, attendance.png")


if __name__ == "__main__":
    main()
