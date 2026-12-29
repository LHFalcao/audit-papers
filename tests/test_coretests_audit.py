"""The audit chain and its minimization over many seeded cases (tests-suite-O3).

Standard library only: a seeded random.Random makes the cases, so a failure is the same on every
run and names its seed. One entry of a random chain is changed in one random column, and
``verify`` must name that entry; what the log keeps of a value stays small whatever its size,
and redacting twice gives what redacting once gave.

STATUS: run on SQLite.
"""
import random
import string
import unittest

from _util import memory_db

from auditpapers import audit
from auditpapers.hashing import canonical_json
from auditpapers.security.redact import redact

SEEDS = range(12)
COLUMNS = ("ts", "actor", "action", "subject_type", "subject_id", "project_id", "details_json", "prev_hash",
           "entry_hash")


def details(rng: random.Random, depth: int = 0):
    kind = rng.choice(("str", "int", "float", "none", "list", "dict") if depth < 3 else ("str", "int"))
    if kind == "str":
        return "".join(rng.choice(string.ascii_letters + " ") for _ in range(rng.choice((0, 5, 50, 400))))
    if kind == "int":
        return rng.randint(-10**6, 10**6)
    if kind == "float":
        return rng.uniform(-1, 1)
    if kind == "none":
        return None
    if kind == "list":
        return [details(rng, depth + 1) for _ in range(rng.choice((0, 3, 20, 21, 40)))]
    return {f"k{i}": details(rng, depth + 1) for i in range(rng.randint(0, 4))}


def parts(value):
    """The value and every value inside it."""
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from parts(item)
    elif isinstance(value, list):
        for item in value:
            yield from parts(item)


class RandomChains(unittest.TestCase):
    def chain(self, rng):
        db = memory_db()
        for i in range(rng.randint(2, 8)):
            audit.append(db, actor=rng.choice(("tool:pilot", "human:owner", "agent:planner")), action=f"a{i}",
                         subject_type="run", subject_id=f"r{i}", project_id=rng.choice((None, "prj_a")),
                         details={"value": details(rng)})
        return db

    def test_a_change_to_one_column_of_one_entry_is_named(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            db = self.chain(rng)
            self.assertEqual(audit.verify(db), (True, None))
            seq = rng.randint(1, audit.head(db)["last_seq"])
            column = rng.choice(COLUMNS)
            with self.subTest(seed=seed, seq=seq, column=column):
                db.execute("DROP TRIGGER audit_log_no_update")
                old = db.one(f"SELECT {column} AS v FROM audit_log WHERE seq = ?", (seq,))["v"]  # nosec B608
                new = "prj_forged" if old is None else (old[:-1] + ("0" if old[-1:] != "0" else "1"))
                db.execute(f"UPDATE audit_log SET {column} = ? WHERE seq = ?", (new, seq))  # nosec B608
                self.assertEqual(audit.verify(db), (False, seq))
            db.close()

    def test_what_the_log_keeps_stays_small(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            value = details(rng)
            with self.subTest(seed=seed):
                # A string is kept as at most MAX_STRING characters or as a hash; a list as at most 20 items.
                for part in parts(audit._minimize({"value": value})):
                    if isinstance(part, str):
                        self.assertLessEqual(len(part), audit.MAX_STRING)
                    elif isinstance(part, list):
                        self.assertLessEqual(len(part), 20)
                big = ["x" * 1000] * rng.randint(21, 500)
                self.assertLess(len(canonical_json(audit._minimize(big))), 120)
                self.assertLess(len(canonical_json(audit._minimize("y" * rng.randint(161, 10**5)))), 120)

    def test_redacting_twice_gives_what_redacting_once_gave(self):
        # Shapes of secrets, made of pieces so that the file itself holds none (test_hygiene).
        samples = ["token ghp_" + "a" * 36, "AKIA" + "ABCDEFGHIJKLMNOP", "API_KEY" + " = 'abcdef123456'",
                   "Authorization: " + "Bearer " + "abcdefghijklmnopqrstuvwxyz012345", "mse 0.375 on ETTh1"]
        for seed in SEEDS:
            rng = random.Random(seed)
            text = " ".join(rng.choice(samples) for _ in range(rng.randint(1, 5)))
            with self.subTest(seed=seed):
                once = redact(text)[0]
                self.assertEqual(redact(once)[0], once)


class AsWords(unittest.TestCase):
    def test_a_short_text_ending_in_a_bracket_is_kept_whole(self):
        """Final review R-0353: a text shorter than the limit lost a last '[' or a start of '[REDACTED', though nothing was cut."""
        for said in ("see x[", "list [RED", "a [", "[REDACTED"):
            with self.subTest(said=said):
                kept = audit.as_words(said)
                self.assertEqual(kept, said)
                self.assertEqual(audit._minimize(kept), kept)


if __name__ == "__main__":
    unittest.main()
