"""Logins and roles for the demo website (step 12.2).

Two roles, never both in one login:

    buyer      one account per person; the username is the buyer ID, so each person has
               their own purchase history. Sees only the shop.
    reviewer   the single username "reviewer". Sees only the review queue.

Accounts live in Streamlit Secrets (typed into Streamlit's website by the owner, never
in the repo). The format, also in web/secrets.example.toml:

    [reviewer]
    password = "..."

    [buyers]
    maya = "..."
    scott = "..."

Safety:
- Passwords are compared in constant time (hmac.compare_digest), and an unknown username
  takes the same work as a known one, so timing does not reveal which usernames exist.
- After MAX_FAILURES wrong passwords for one username within LOCK_SECONDS, that username
  is locked for LOCK_SECONDS. The count lives in the app's memory (all visitors share one
  process); a restart clears it.
- The role is checked in code on every action (require_role), not only by what the
  screen shows.
"""

import hmac
import re
import time
from dataclasses import dataclass, field

REVIEWER = "reviewer"
ROLES = ("buyer", "reviewer")
USERNAME = re.compile(r"^[a-z0-9_]{2,20}$")
MIN_PASSWORD = 8
MAX_FAILURES = 5
LOCK_SECONDS = 300


class AccountsError(ValueError):
    """The account list in Secrets is missing or wrong (the app then refuses every login)."""


class NotAllowed(PermissionError):
    """An action was tried by a login without the right role."""


@dataclass(frozen=True)
class Accounts:
    reviewer_password: str
    buyers: dict[str, str]      # username -> password


@dataclass(frozen=True)
class Login:
    username: str
    role: str                   # "buyer" or "reviewer"


def normalize(username: str) -> str:
    """Usernames are case-insensitive and ignore spaces around them."""
    return (username or "").strip().lower()


def load_accounts(secrets) -> Accounts:
    """Read and check the accounts from Streamlit Secrets (or any mapping like it).

    Refuses: no reviewer password, no buyers, a username that is not 2 to 20 lowercase
    letters, digits or underscores, a buyer called "reviewer", two buyers that differ only
    in case, and any password shorter than MIN_PASSWORD.
    """
    try:
        reviewer_password = str(secrets["reviewer"]["password"])
        raw_buyers = dict(secrets["buyers"])
    except (KeyError, TypeError) as e:
        raise AccountsError("Secrets need a [reviewer] password and a [buyers] table") from e
    if len(reviewer_password) < MIN_PASSWORD:
        raise AccountsError(f"the reviewer password needs at least {MIN_PASSWORD} characters")
    if not raw_buyers:
        raise AccountsError("[buyers] has no accounts")
    buyers = {}
    for name, password in raw_buyers.items():
        username = normalize(name)
        if not USERNAME.match(username):
            raise AccountsError(f"buyer username {name!r}: use 2 to 20 lowercase letters, "
                                "digits or underscores")
        if username == REVIEWER:
            raise AccountsError('no buyer account may be called "reviewer"')
        if username in buyers:
            raise AccountsError(f"buyer username {username!r} is listed twice")
        password = str(password)
        if len(password) < MIN_PASSWORD:
            raise AccountsError(f"the password for {username!r} needs at least "
                                f"{MIN_PASSWORD} characters")
        buyers[username] = password
    return Accounts(reviewer_password=reviewer_password, buyers=buyers)


def _same(given: str, expected: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@dataclass
class LoginGuard:
    """Counts wrong passwords per username and locks a username for a while after too many.

    clock is for tests.
    """
    clock: callable = time.time
    failures: dict[str, list[float]] = field(default_factory=dict)

    def locked_for(self, username: str) -> float:
        """Seconds until this username may try again (0: not locked)."""
        now = self.clock()
        recent = [t for t in self.failures.get(username, []) if now - t < LOCK_SECONDS]
        self.failures[username] = recent
        if len(recent) < MAX_FAILURES:
            return 0.0
        return LOCK_SECONDS - (now - recent[-1])

    def check(self, accounts: Accounts, username: str, password: str) -> Login | None:
        """The login, or None for a wrong username or password. Raises NotAllowed if locked.

        The same work is done whether or not the username exists.
        """
        username = normalize(username)
        wait = self.locked_for(username)
        if wait > 0:
            raise NotAllowed(f"Too many wrong passwords. Try again in {int(wait // 60) + 1} "
                             "minute(s).")
        password = password or ""
        if username == REVIEWER:
            ok, role = _same(password, accounts.reviewer_password), "reviewer"
        elif username in accounts.buyers:
            ok, role = _same(password, accounts.buyers[username]), "buyer"
        else:
            _same(password, "x" * MIN_PASSWORD)          # same work as a real check
            ok, role = False, None
        if not ok:
            self.failures.setdefault(username, []).append(self.clock())
            return None
        self.failures.pop(username, None)
        return Login(username=username, role=role)


def require_role(login: Login | None, role: str) -> Login:
    """Refuse an action unless this login has exactly this role. Returns the login."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    if login is None or login.role != role:
        raise NotAllowed(f"Only a {role} login can do this.")
    return login
