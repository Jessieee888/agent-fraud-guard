"""Reviewer dashboard (step 10.4). Local only, no login.

    uv run streamlit run dashboard/app.py --server.address localhost   (opens http://localhost:8501)

Four tabs, all read from the logs on every refresh:
- Fraud checks: every checked checkout, counts per tier, filters and a detail view.
- Review queue: approve or reject held orders and appealed blocks (review_log.decide).
- Watchlist: paid orders Model B finds unusual; mark fraud or fine (watchlist.mark).
- Feedback: flag rate, flag precision and the watchlist numbers per day (feedback.py).

For a person, never the agent. The reviewer here is the demo user, so the feedback
numbers show how the loop works, not how good the models are.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent_payments import feedback, review_log, watchlist  # noqa: E402
from dashboard import data  # noqa: E402

st.set_page_config(page_title="Fraud review", layout="wide")
st.title("Fraud review")
st.caption("Runs on this computer only, without a login. Everything is read from the logs, "
           "so closing or restarting the dashboard loses nothing. The reviewer here is the "
           "demo user: the numbers show how the loop works, not model quality.")
if st.button("Refresh"):
    st.rerun()

for message in st.session_state.pop("flash", []):
    st.success(message)


def flash(message: str) -> None:
    st.session_state.setdefault("flash", []).append(message)


def pct(value) -> str:
    return "-" if value is None else f"{value:.0%}"


try:
    rows = data.checks()
    reviews_waiting = data.queue()
except ValueError as e:                     # a broken log: say so, never guess
    st.error(f"Cannot read the logs: {e}")
    st.stop()

tab_checks, tab_queue, tab_watch, tab_feedback = st.tabs(
    ["Fraud checks", f"Review queue ({len(reviews_waiting)})", "Watchlist", "Feedback"])

# ---- Fraud checks ------------------------------------------------------------------------
with tab_checks:
    if not rows:
        st.info("No fraud checks logged yet. Chat with the agent (scripts/chat.py) and they "
                "appear here.")
    else:
        counts = data.tier_counts(rows)
        for column, (name, n) in zip(st.columns(len(counts)), counts.items()):
            column.metric(name, n)
        f1, f2, f3 = st.columns(3)
        actions = f1.multiselect("Action", data.ACTION_ORDER + ["not scored"],
                                 default=["confirm", "hold", "block"], key="f_action")
        buyers = f2.multiselect("Buyer", sorted({r["buyer_id"] for r in rows}), key="f_buyer")
        stores = f3.multiselect("Store", sorted({r["store"] for r in rows}), key="f_store")
        shown = [r for r in rows
                 if (r["action"] if r["fraud_check"] == "done" else "not scored") in actions
                 and (not buyers or r["buyer_id"] in buyers)
                 and (not stores or r["store"] in stores)]
        st.caption(f"{len(shown)} of {len(rows)} checkouts (the last check of each).")
        if not shown:
            st.info("No checkouts match these filters.")
        else:
            st.dataframe(data.checks_frame(shown), hide_index=True,
                         column_config={"amount": st.column_config.NumberColumn(format="$%.2f"),
                                        "score": st.column_config.NumberColumn(format="%.3f")})
            labels = {f"{r['checkout_id']} ({r['buyer_id']}, {r['store']})": r for r in shown}
            pick = st.selectbox("Details for", list(labels), key="detail")
            r = labels[pick]
            st.markdown(f"**{data.items_text(r['items'])}**, "
                        f"{'-' if r['amount'] is None else f'${r['amount'] / 100:,.2f}'} at "
                        f"{r['store']}, checked {data.when(r['ts_epoch'])}, {r['paid']}")
            if r["fraud_check"] != "done":
                st.warning(f"Not scored ({r['fraud_check']}): {r['problem']}")
            else:
                st.write(f"Final action **{r['action']}**. Model A said {r['model_action']} "
                         f"(score {r['score']:.3f}).")
                for hit in r["rule_hits"] or []:
                    st.write(f"- Rule {hit['rule']} -> {hit['action']}: {hit['reason']}")
                st.write("Reasons shown to the buyer:")
                for reason in r["reasons"] or ["(none)"]:
                    st.write(f"- {reason}")
                if r["model_reasons"]:
                    st.write("Model A's top contributions (SHAP):")
                    for reason in r["model_reasons"]:
                        st.write(f"- {reason['text']} (push +{reason['push']:.2f})")
                if r["review_ref"]:
                    st.write(f"Review {r['review_ref']}: {r['review_status']}")
                if r["approval_ref"]:
                    st.write(f"Allowed by approval {r['approval_ref']} "
                             f"(was {r['action_before_review']}).")
                with st.expander("Fields sent to the fraud API"):
                    st.json(r["fields"] or {})

# ---- Review queue ----------------------------------------------------------------------
with tab_queue:
    st.caption("Approve lets the buyer re-order exactly this cart once within 24 hours. "
               "Notes stay internal: the buyer never sees them.")
    if not reviews_waiting:
        st.info("Nothing needs a decision.")
    for review in reviews_waiting:
        ref = review["ref"]
        status = review_log.status(review)
        with st.container(border=True):
            st.markdown(f"**{ref}** · {status} · {review['buyer_id']} · "
                        f"${review['amount'] / 100:,.2f} at {data.store_name(review['merchant_url'])}"
                        f": {data.items_text(review['items'])}")
            st.write(f"{review['action']} (model said {review['api_action']}, score "
                     f"{review['score']:.3f}), opened {data.when(review['ts_epoch'])}")
            for hit in review["rule_hits"]:
                st.write(f"- Rule {hit['rule']} -> {hit['action']}: {hit['reason']}")
            for reason in review.get("model_reasons", []):
                st.write(f"- {reason['text']} (push +{reason['push']:.2f})")
            note = st.text_input("Note (internal)", key=f"note_{ref}")
            approve, reject = st.columns(2)
            for column, label, decision in ((approve, "Approve", "approved"),
                                            (reject, "Reject", "rejected")):
                if column.button(label, key=f"{decision}_{ref}"):
                    try:
                        review_log.decide(ref, decision, note)
                        flash(f"{ref} {decision}.")
                    except review_log.ReviewRefused as e:
                        flash(f"{ref}: refused, {e}")
                    st.rerun()

# ---- Watchlist ---------------------------------------------------------------------------
with tab_watch:
    st.caption("Paid orders Model A allowed or confirmed whose Model B score is at or above "
               "the line only 3.5% of training orders reach. A verdict is recorded only: the "
               "order is already paid. B's reasons describe the order; they are not an exact "
               "breakdown of B's score.")
    try:
        listed = watchlist.watchlist()
    except ValueError as e:
        st.error(f"Cannot read the logs: {e}")
        listed = []
    show_marked = st.toggle("Show marked orders too", key="w_marked")
    shown = [o for o in listed if show_marked or o["verdict"] is None]
    if not shown:
        st.info("Nothing on the watchlist." if not listed else "Every listed order is marked.")
    by_buyer: dict[str, list] = {}
    for order in shown:
        by_buyer.setdefault(order["buyer_id"], []).append(order)
    for buyer, group in by_buyer.items():
        st.subheader(f"{buyer} ({len(group)} order{'s' if len(group) != 1 else ''})")
        for order in group:
            ref = order["ref"]
            with st.container(border=True):
                st.markdown(f"**{ref}** · {order['verdict'] or 'unmarked'} · "
                            f"${order['amount'] / 100:,.2f} at "
                            f"{data.store_name(order['merchant_url'])}: "
                            f"{data.items_text(order['items'])}")
                st.write(f"Model A {order['action']} (score {order['a_score']:.3f}); Model B "
                         f"{order['b_score']:.3f}, {watchlist.percent(order['b_share'])} of "
                         f"training orders score this high or higher. "
                         f"Checked {data.when(order['ts_epoch'])}.")
                for reason in order["reasons"][:3]:
                    st.write(f"- {reason['text']}")
                with st.expander("All B reasons"):
                    for reason in order["reasons"]:
                        st.write(f"- {reason['text']}")
                if order["verdict"] is None:
                    note = st.text_input("Note (internal)", key=f"wnote_{ref}")
                    fraud, fine = st.columns(2)
                    for column, label, verdict in ((fraud, "Fraud", "fraud"),
                                                   (fine, "Fine", "fine")):
                        if column.button(label, key=f"{verdict}_{ref}"):
                            try:
                                watchlist.mark([ref], verdict, note)
                                flash(f"{ref} marked {verdict}.")
                            except watchlist.WatchRefused as e:
                                flash(f"{ref}: refused, {e}")
                            st.rerun()
                elif order["note"]:
                    st.write(f"Note: {order['note']}")

# ---- Feedback ----------------------------------------------------------------------------
with tab_feedback:
    try:
        rates = feedback.flag_rates()
        precision = feedback.flag_precision()
        watch_days = feedback.watch_summary()
    except ValueError as e:
        st.error(f"Cannot read the logs: {e}")
        st.stop()
    st.subheader("Flag rate")
    st.caption("Share of scored checkouts whose final action was confirm, hold or block. "
               "One checkout counts once (its last check).")
    if not rates:
        st.info("No fraud checks logged yet.")
    else:
        st.dataframe(pd.DataFrame([{
            "day": day, "checks": d["checks"], "allow": d["allow"], "confirm": d["confirm"],
            "hold": d["hold"], "block": d["block"], "flag rate": pct(d["flag_rate"]),
            "hold rate": pct(d["hold_rate"]), "re-orders": d["reorders"],
            "not scored": d["not_scored"]} for day, d in rates.items()]), hide_index=True)

    st.subheader("Flag precision")
    st.caption("Of the holds a reviewer decided, the share rejected (the flag was right), by "
               "the day of the hold. Blocks are counted apart: they are decided only on appeal.")
    if not precision["days"]:
        st.info("No reviews yet.")
    else:
        def precision_frame(tallies):
            return pd.DataFrame([{
                "": name, "holds": t["holds"], "rejected": t["rejected"],
                "approved": t["approved"], "pending": t["pending"],
                "precision": pct(t["precision"]), "blocks": t["blocks"],
                "appealed + decided": t["block_decided"], "upheld": pct(t["block_upheld"]),
                "not appealed": t["block_not_appealed"]} for name, t in tallies.items()])
        st.dataframe(precision_frame(precision["days"]), hide_index=True)
        st.caption("By source: model = Model A asked for hold or block; rules = a rule raised it.")
        st.dataframe(precision_frame(precision["sources"]), hide_index=True)

    days = [d for d in rates if d != feedback.ALL_DAYS]
    if len(days) >= 2:
        st.subheader("Over time")
        chart = pd.DataFrame({
            "flag rate": [rates[d]["flag_rate"] for d in days],
            "flag precision": [precision["days"].get(d, {}).get("precision") for d in days],
        }, index=pd.Index(days, name="day"))
        st.line_chart(chart * 100, y_label="percent")

    st.subheader("Model B watchlist")
    st.caption("Per day of the check: paid orders B looked at, how many passed its line, and "
               "of those marked, the share marked fraud.")
    if not watch_days:
        st.info("No paid orders for B to look at yet.")
    else:
        st.dataframe(pd.DataFrame([{
            "day": day, "paid orders B saw": d["scored"], "on list": d["on_list"],
            "list rate": pct(d["list_rate"]), "fraud": d["fraud"], "fine": d["fine"],
            "unmarked": d["unmarked"], "share fraud": pct(d["fraud_share"])}
            for day, d in watch_days.items()]), hide_index=True)

    st.subheader("Why B was wrong")
    st.caption(data.PATTERNS_CAPTION)
    patterns = feedback.watch_patterns()
    if not patterns["reason"]:
        st.info("No watchlist order is marked yet.")
    for name, groups in patterns.items():
        if groups:
            st.markdown(f"**{data.PATTERN_TITLES[name]}**")
            st.dataframe(data.patterns_frame(groups), hide_index=True)
