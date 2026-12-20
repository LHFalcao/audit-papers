"""The software a run records: the release of SciPy too, which the statistical tests run on (numerics, ADR-042)."""
import builtins
import json
import unittest
from unittest import mock

import scipy

from auditpapers import codestate, contracts


class Environment(unittest.TestCase):
    def test_it_names_the_release_of_scipy(self):
        found = codestate.environment()
        self.assertEqual(found["scipy"], scipy.__version__)
        self.assertEqual(set(found), {"python", "numpy", "pandas", "scipy", "system", "machine"})

    def test_without_scipy_it_says_none_and_does_not_fail(self):
        real = builtins.__import__

        def no_scipy(name, *args, **more):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("No module named 'scipy'")
            return real(name, *args, **more)

        with mock.patch.object(builtins, "__import__", no_scipy):
            found = codestate.environment()
        self.assertIsNone(found["scipy"])
        self.assertEqual(found["numpy"], codestate.numpy.__version__)

    def test_it_holds_versions_only_and_fits_the_manifest_of_a_run(self):
        found = codestate.environment()
        self.assertTrue(all(value is None or isinstance(value, str) for value in found.values()))
        json.dumps(found)
        # The manifest of a run takes any object there: a new key needs no change of the contract.
        self.assertEqual(contracts.schema("run_manifest")["properties"]["environment"], {"type": "object"})


if __name__ == "__main__":
    unittest.main()
