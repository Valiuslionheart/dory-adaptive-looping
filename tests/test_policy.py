import unittest

from dory_adaptive_looping.policy import DifficultyEstimator


class DifficultyEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.estimator = DifficultyEstimator()

    def test_short_direct_question_uses_one_loop(self):
        decision = self.estimator.estimate("What is the capital of France?")
        self.assertEqual(decision.loop_count, 1)
        self.assertEqual(decision.level, "simple")

    def test_ordinary_calculation_uses_two_loops(self):
        prompt = (
            "A ball is dropped from rest. Taking g = 10 m/s^2 and no air "
            "resistance, how many metres does it fall in 3 s?"
        )
        decision = self.estimator.estimate(prompt)
        self.assertEqual(decision.loop_count, 2)

    def test_derivation_and_proof_use_three_loops(self):
        prompt = (
            "Derive the closed-form expression for the recurrence relation "
            "and prove that the result holds for every positive integer n."
        )
        decision = self.estimator.estimate(prompt)
        self.assertEqual(decision.loop_count, 3)

    def test_long_code_architecture_request_uses_four_loops(self):
        fence = chr(96) * 3
        prompt = f"""
        Design and implement a fault-tolerant distributed task scheduler.
        Debug the following Python code and explain the architecture trade-offs.
        Include tests, failure recovery, concurrency control, and observability.

        {fence}python
        def schedule(tasks):
            return dispatch(tasks)
        {fence}
        """
        decision = self.estimator.estimate(prompt)
        self.assertEqual(decision.loop_count, 4)

    def test_decision_is_deterministic(self):
        prompt = "Explain why the second loop improves the answer."
        self.assertEqual(
            self.estimator.estimate(prompt),
            self.estimator.estimate(prompt),
        )

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            self.estimator.estimate("   ")


if __name__ == "__main__":
    unittest.main()
