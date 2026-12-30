"""Flag rate and flag precision per day (step 10.2), the Model B watchlist (10.3) and why B
was wrong (12.9). Read only.

    uv run python scripts/feedback_report.py

Reads logs/fraud_checks.jsonl, logs/reviews.jsonl, logs/purchases.jsonl and
logs/watchlist.jsonl (agent_payments/feedback.py says
exactly what is counted). In this project the reviewer is the demo user, so the numbers
show how the feedback loop works, not how good the model is.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_payments import feedback  # noqa: E402

NOTE = ("Note: the reviewer here is the demo user, so these numbers show how the loop "
        "works, not model quality.")


def _pct(value) -> str:
    return "-" if value is None else f"{value:.0%}"


def rates_table(days: dict) -> list[str]:
    lines = [f"{'day':<11}{'checks':>7}{'allow':>7}{'confirm':>9}{'hold':>6}{'block':>7}"
             f"{'flag rate':>11}{'hold rate':>11}{'re-orders':>11}{'not scored':>12}"]
    for day, d in days.items():
        lines.append(f"{day:<11}{d['checks']:>7}{d['allow']:>7}{d['confirm']:>9}{d['hold']:>6}"
                     f"{d['block']:>7}{_pct(d['flag_rate']):>11}{_pct(d['hold_rate']):>11}"
                     f"{d['reorders']:>11}{d['not_scored']:>12}")
    return lines


def precision_table(rows: dict) -> list[str]:
    lines = [f"{'':<11}{'holds':>6}{'rejected':>10}{'approved':>10}{'pending':>9}"
             f"{'precision':>11}{'blocks':>8}{'appealed+decided':>18}{'upheld':>8}"
             f"{'not appealed':>14}"]
    for name, t in rows.items():
        lines.append(f"{name:<11}{t['holds']:>6}{t['rejected']:>10}{t['approved']:>10}"
                     f"{t['pending']:>9}{_pct(t['precision']):>11}{t['blocks']:>8}"
                     f"{t['block_decided']:>18}{_pct(t['block_upheld']):>8}"
                     f"{t['block_not_appealed']:>14}")
    return lines


def watch_table(days: dict) -> list[str]:
    lines = [f"{'day':<11}{'paid orders B saw':>18}{'on list':>9}{'list rate':>11}"
             f"{'fraud':>7}{'fine':>6}{'unmarked':>10}{'share fraud':>13}"]
    for day, d in days.items():
        lines.append(f"{day:<11}{d['scored']:>18}{d['on_list']:>9}{_pct(d['list_rate']):>11}"
                     f"{d['fraud']:>7}{d['fine']:>6}{d['unmarked']:>10}"
                     f"{_pct(d['fraud_share']):>13}")
    return lines


PATTERN_TITLES = {"reason": "B's top reason", "buyer": "Buyer type", "profile": "Profile"}


def patterns_table(groups: dict) -> list[str]:
    width = max([len(name) for name in groups] + [5]) + 2
    lines = [f"{'group':<{width}}{'marked':>7}{'fine':>6}{'fraud':>7}{'share fraud':>13}"]
    for name, g in groups.items():
        few = "   (fewer than 10 marks)" if g["few"] else ""
        lines.append(f"{name:<{width}}{g['marked']:>7}{g['fine']:>6}{g['fraud']:>7}"
                     f"{_pct(g['fraud_share']):>13}{few}")
    return lines


def report() -> str:
    rates = feedback.flag_rates()
    precision = feedback.flag_precision()
    out = ["Flag rate (final action, one line per scored checkout)"]
    out += rates_table(rates) if rates else ["  No fraud checks logged yet."]
    out += ["", "Flag precision (reviewer rejected / decided holds, by day the order was held)"]
    out += precision_table(precision["days"]) if precision["days"] else ["  No reviews yet."]
    if precision["days"]:
        out += ["", "By source (model = Model A asked for hold or block; rules = a rule raised it)"]
        out += precision_table(precision["sources"])
    watch = feedback.watch_summary()
    out += ["", "Model B watchlist (paid orders A allowed or confirmed; on list = B score in "
            "its top 3.5% line; share fraud = fraud / marked)"]
    out += watch_table(watch) if watch else ["  No paid orders for B to look at yet."]
    patterns = feedback.watch_patterns()
    out += ["", "Why B was wrong (marked watchlist orders; top reason = the feature furthest "
            "from normal, a hint, not proof)"]
    if not patterns["reason"]:
        out += ["  No watchlist order is marked yet."]
    for name, groups in patterns.items():
        if groups:
            out += [f"{PATTERN_TITLES[name]}:"] + patterns_table(groups)
    out += ["", NOTE]
    return "\n".join(out)


def main(argv=None) -> int:
    try:
        print(report())
    except ValueError as e:          # a broken log: say so, never guess
        print(f"Cannot read the logs: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
