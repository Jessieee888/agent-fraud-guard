"""The reviewer page of the demo website (step 12.5): review queue, fraud checks, feedback.

Only the "reviewer" login gets here (web/app.py), and every action checks the role again
in code: approve, reject, reset. It reads and writes the website's own logs (logs/web/
on the server), never the logs on Jesslyn's computer.

Not here: the Model B watchlist. It needs LightGBM and scikit-learn, which the website
does not install (the model runs on Render); it stays in the local dashboard.
"""

import io
import zipfile
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from agent_payments import check_log, feedback, review_log, store_log, tool_log, watchlist
from dashboard import data
from web import auth, gemini_log

LOG_MODULES = (store_log, tool_log, check_log, review_log, watchlist, gemini_log)


def pct(value) -> str:
    return "-" if value is None else f"{value:.0%}"


def decide(login: auth.Login, ref: str, decision: str, note: str) -> None:
    auth.require_role(login, "reviewer")
    try:
        review_log.decide(ref, decision, note)
        st.session_state["flash"] = f"{ref} {decision}. The buyer sees it on their page."
    except review_log.ReviewRefused as e:
        st.session_state["flash_error"] = f"{ref}: refused, {e}"
    st.rerun()


def reset_logs(login: auth.Login) -> list[str]:
    """Delete the website's log files (orders, checks, reviews). Returns the files removed.

    Today's message and order limits are kept in memory, so a reset cannot be used to
    get around them.
    """
    auth.require_role(login, "reviewer")
    removed = []
    for module in LOG_MODULES:
        path = module.log_path()
        if path.exists():
            path.unlink()
            removed.append(path.name)
    return removed


def logs_zip(login: auth.Login) -> bytes:
    """The website's log files as one zip (only the files that exist), for the reviewer."""
    auth.require_role(login, "reviewer")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for module in LOG_MODULES:
            path = module.log_path()
            if path.exists():
                archive.write(path, arcname=path.name)
    return buffer.getvalue()


def download_section(login: auth.Login) -> None:
    st.caption("Download the website's logs (orders, fraud checks, reviews) as a zip, for "
               "example before the website sleeps and starts empty. To look at them in the "
               "local dashboard, unzip into a folder and point the log paths at it.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    st.download_button("Download logs (zip)", data=logs_zip(login),
                       file_name=f"website_logs_{stamp}.zip", mime="application/zip",
                       key="download_logs")


def queue_tab(login: auth.Login, waiting: list[dict]) -> None:
    st.caption("Approve lets the buyer buy exactly this cart again once within 24 hours. "
               "Notes stay internal: the buyer never sees them or the score.")
    if not waiting:
        st.info("Nothing needs a decision.")
    for review in waiting:
        ref = review["ref"]
        with st.container(border=True):
            st.markdown(f"**{ref}** · {review_log.status(review)} · buyer "
                        f"**{review['buyer_id']}** · ${review['amount'] / 100:,.2f} at "
                        f"{data.store_name(review['merchant_url'])}: "
                        f"{data.items_text(review['items'])}")
            st.write(f"{review['action']} (Model A said {review['api_action']}, score "
                     f"{review['score']:.3f}), opened {data.when(review['ts_epoch'])}")
            for hit in review["rule_hits"]:
                st.write(f"- Rule {hit['rule']} -> {hit['action']}: {hit['reason']}")
            for reason in review.get("model_reasons") or []:
                st.write(f"- {reason['text']} (push +{reason['push']:.2f})")
            note = st.text_input("Note (internal)", key=f"note_{ref}")
            approve, reject = st.columns(2)
            if approve.button("Approve", key=f"approved_{ref}", type="primary"):
                decide(login, ref, "approved", note)
            if reject.button("Reject", key=f"rejected_{ref}"):
                decide(login, ref, "rejected", note)


def checks_tab(rows: list[dict]) -> None:
    if not rows:
        st.info("No fraud checks yet. They appear here when buyers shop.")
        return
    counts = data.tier_counts(rows)
    for column, (name, n) in zip(st.columns(len(counts)), counts.items()):
        column.metric(name, n)
    st.dataframe(data.checks_frame(rows), hide_index=True,
                 column_config={"amount": st.column_config.NumberColumn(format="$%.2f"),
                                "score": st.column_config.NumberColumn(format="%.3f")})
    labels = {f"{r['checkout_id']} ({r['buyer_id']}, {r['store']})": r for r in rows}
    r = labels[st.selectbox("Details for", list(labels), key="detail")]
    if r["fraud_check"] != "done":
        st.warning(f"Not scored ({r['fraud_check']}): {r['problem']}")
        return
    st.write(f"Final action **{r['action']}**. Model A said {r['model_action']} "
             f"(score {r['score']:.3f}). {r['paid']}.")
    for hit in r["rule_hits"] or []:
        st.write(f"- Rule {hit['rule']} -> {hit['action']}: {hit['reason']}")
    for reason in r["model_reasons"] or []:
        st.write(f"- {reason['text']} (push +{reason['push']:.2f})")
    with st.expander("Fields sent to the fraud API"):
        st.json(r["fields"] or {})


def feedback_tab() -> None:
    rates = feedback.flag_rates()
    precision = feedback.flag_precision()
    st.subheader("Flag rate")
    st.caption("Share of scored checkouts whose final action was confirm, hold or block.")
    if not rates:
        st.info("No fraud checks yet.")
    else:
        st.dataframe(pd.DataFrame([{
            "day": day, "checks": d["checks"], "allow": d["allow"], "confirm": d["confirm"],
            "hold": d["hold"], "block": d["block"], "flag rate": pct(d["flag_rate"]),
            "re-orders": d["reorders"], "not scored": d["not_scored"]}
            for day, d in rates.items()]), hide_index=True)
    st.subheader("Flag precision")
    st.caption("Of the holds you decided, the share you rejected (the flag was right). Here "
               "the reviewers are the demo's visitors, so this shows how the loop works, "
               "not how good the model is.")
    if not precision["days"]:
        st.info("No decisions yet.")
    else:
        st.dataframe(pd.DataFrame([{
            "day": day, "holds": t["holds"], "rejected": t["rejected"],
            "approved": t["approved"], "pending": t["pending"],
            "precision": pct(t["precision"]), "blocks": t["blocks"]}
            for day, t in precision["days"].items()]), hide_index=True)


def reset_section(login: auth.Login) -> None:
    with st.expander("Reset the demo"):
        st.write("Deletes every order, fraud check and review on this website, so the demo "
                 "starts empty. Accounts and today's limits stay.")
        sure = st.checkbox("Yes, delete all orders and reviews", key="reset_sure")
        if st.button("Reset demo", key="reset", disabled=not sure):
            removed = reset_logs(login)
            st.session_state["flash"] = (f"Demo reset ({len(removed)} log files deleted)."
                                         if removed else "Demo reset (nothing to delete).")
            st.rerun()


def page(login: auth.Login) -> None:
    auth.require_role(login, "reviewer")
    st.title("Review queue")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    if "flash_error" in st.session_state:
        st.error(st.session_state.pop("flash_error"))
    if st.button("Refresh", key="refresh"):
        st.rerun()
    try:
        rows = data.checks()
        waiting = data.queue()
    except ValueError as e:            # a broken log: say so, never guess
        st.error(f"Cannot read the logs: {e}")
        return
    queue, checks, numbers = st.tabs([f"Waiting ({len(waiting)})", "Fraud checks", "Feedback"])
    with queue:
        queue_tab(login, waiting)
    with checks:
        checks_tab(rows)
    with numbers:
        feedback_tab()
    download_section(login)
    reset_section(login)
