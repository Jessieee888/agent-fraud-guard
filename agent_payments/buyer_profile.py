"""Mock buyer profiles (step 5.1).

Model A uses three buyer facts that a real store knows from the saved card
and the account: card network, card type and email domain. This demo has no
real accounts, so each demo buyer gets a fixed profile here.

Rules:
- Only these three facts. No card numbers, no full email addresses, no
  credentials. The AP2 payment itself still uses the codelab's "Demo card",
  which is not linked to this profile (a stated limitation).
- The buyer comes from the ADK session (tool_context.user_id), never from a
  value Gemini fills in.
- An unknown buyer raises UnknownBuyer, so the fraud check fails and nothing is
  paid. Sending "missing" values instead would hide a setup mistake.
- The values are staged by us, so the model's reaction to them in the demo is
  staged too (see CLAUDE.md, known limits). Every value is one the model
  learned in training (tests check this against fraud_api/artifacts/categories.json).
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BuyerProfile:
    card_network: str   # e.g. "visa", "mastercard"
    card_type: str      # "debit" or "credit"
    email_domain: str   # only the part after the @, e.g. "gmail.com"


PROFILES = {
    "alice": BuyerProfile(card_network="visa", card_type="debit", email_domain="gmail.com"),
    "bob": BuyerProfile(card_network="mastercard", card_type="credit", email_domain="yahoo.com"),
    # "user" is the default buyer name in ADK's web UI (adk web)
    "user": BuyerProfile(card_network="visa", card_type="credit", email_domain="gmail.com"),
}


# Made-up profiles a website buyer picks from (step 12.3). Same three facts, same rules.
CHOICES = {
    "Visa debit, gmail.com": BuyerProfile("visa", "debit", "gmail.com"),
    "Visa credit, gmail.com": BuyerProfile("visa", "credit", "gmail.com"),
    "Mastercard credit, yahoo.com": BuyerProfile("mastercard", "credit", "yahoo.com"),
    "American Express credit, outlook.com": BuyerProfile("american express", "credit", "outlook.com"),
    "Discover credit, anonymous.com": BuyerProfile("discover", "credit", "anonymous.com"),
}


def set_profile(buyer_id: str, choice: str) -> None:
    """Give a website buyer one of CHOICES (by its label). An unknown label raises KeyError.

    The website calls this from the login (the buyer ID), never from what Gemini says.
    """
    PROFILES[buyer_id] = CHOICES[choice]


def profile_label(buyer_id: str) -> str | None:
    """The CHOICES label of this buyer's profile, or None if it is not one of them."""
    profile = PROFILES.get(buyer_id)
    return next((label for label, p in CHOICES.items() if p == profile), None)


class UnknownBuyer(Exception):
    """The session's buyer has no profile, so they cannot be checked or pay."""


def get_profile(buyer_id: str) -> dict:
    """The buyer's profile as a dict with card_network, card_type and email_domain."""
    try:
        return asdict(PROFILES[buyer_id])
    except KeyError:
        raise UnknownBuyer(f"no buyer profile for {buyer_id!r}") from None
