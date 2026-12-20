"""The job container itself: the example model through `docker_runner` in `auditpapers-cpu:1`.

executors-G3: every other test of `docker_runner` uses a stand-in for docker. This one starts a
real container, as `flow try-job` does (synthetic data, lookback 48, horizon 24, seeds 1 and 2),
and is skipped, never passed, where the image is not built: nothing is pulled or built here.
"""

import unittest
from pathlib import Path

from _util import DRAFT_PROTOCOL_DIR, temp_home

from auditpapers import agentrun

IMAGE_PRESENT = agentrun.image_id(agentrun.JOB_IMAGE) is not None


@unittest.skipUnless(IMAGE_PRESENT, f"the image {agentrun.JOB_IMAGE} is not built here (docker build -t "
                                    f"{agentrun.JOB_IMAGE} .)")
class ExampleModelInTheImage(unittest.TestCase):
    def test_the_container_gives_the_predictions_of_the_harness(self):
        with temp_home() as scratch:
            inputs = agentrun.load_inputs(DRAFT_PROTOCOL_DIR, scratch, data="synthetic", synthetic_rows=1200,
                                          overrides={"lookback": 48, "horizon": 24, "seeds": [1, 2]})
            found = agentrun.job_trial(inputs, agentrun.docker_runner(timeout_s=600), Path(scratch) / "try")
        self.assertIsNone(found["error"])
        self.assertEqual((found["ran"], found["seeds"]), (True, [1, 2]))
        self.assertTrue(found["same"], found["largest_difference"])


if __name__ == "__main__":
    unittest.main()
