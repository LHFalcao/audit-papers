"""What a text that leaves this machine must not hold: an address, a personal path, a person, a secret.

One list of checks for every text that leaves: the repository scan before a commit
(tests/test_hygiene.py), the submission bundle (submission.py), which fails on any finding in any
file of the bundle, and the release folder (release.py).

`findings` reads one text and returns one sentence per finding, with the line. It is a filter
for accidents, not a proof of anonymity: it knows the shapes below and nothing of who the
authors are. The names an article must not show are the article's keep-out list (keepout.py).
"""

from __future__ import annotations

import re

from .security.redact import redact

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = ("example.org", "example.com", "users.noreply.github.com")
# The last alternative is written in two pieces so that this file does not hold what it looks for.
USER_PATH = re.compile(r"(?i)(c:\\users\\|/users/[a-z]|/home/[a-z]|/sessi" r"ons/)")
# An actor of a person, in any quote. The whole token is read, to the next space, quote or
# bracket, and a space after the colon is allowed. A token that starts with a letter of any
# alphabet or a digit is a name; one that starts with anything else is a pattern (a wildcard in
# SQL, a placeholder in a docstring), not an actor.
PERSON_ACTOR = re.compile(r"\bhuman:\s*([^\W_][^\s'\"`,;)}\]>]*)")
OWNER = ("owner",)


def actors(text: str) -> list[str]:
    """The human actors a text names, without the punctuation that ends a sentence."""
    return [found.rstrip(".:!?") for found in PERSON_ACTOR.findall(text)]


def email_allowed(address: str) -> bool:
    """True when the domain of the address is an allowed domain, or a subdomain of one."""
    domain = address.rsplit("@", 1)[-1].lower()
    return any(domain == allowed or domain.endswith("." + allowed) for allowed in ALLOWED_EMAIL_DOMAINS)


def findings(text: str, *, people: tuple[str, ...] = OWNER) -> list[str]:
    """One sentence per thing of ``text`` that must not leave: where it is, and what kind it is.

    ``people``: the human actors the text may name (the owner, by role). What was found is not
    quoted, so that a finding can be shown or logged without repeating it.
    """
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if any(not email_allowed(address) for address in EMAIL.findall(line)):
            found.append(f"line {number}: an e-mail address")
        if USER_PATH.search(line):
            found.append(f"line {number}: a path of a personal machine")
        if any(actor not in people for actor in actors(line)):
            found.append(f"line {number}: names a person as an actor")
        if set(redact(line)[1]) - {"email"}:       # an address is the first check's, with its allowed domains
            found.append(f"line {number}: looks like a secret")
    return found
