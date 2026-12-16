import unittest

import reserve_model as model
import run_all as analysis


class UniformPaymentRegression(unittest.TestCase):
    def test_channel_payment_search_can_cross_zero_pledge_plateau(self):
        results = analysis.analyze(analysis.BASE)
        self.assertAlmostEqual(results["sigma_u_chan"], 0.01787, places=4)
        self.assertAlmostEqual(results["vVolSigChan"], 0.63204, places=4)
        self.assertLessEqual(results["brVChan"], 1e-10)

    def test_eight_economy_cycle_is_excluded_from_payment_search(self):
        spec = dict(analysis.BASE, members="all8")
        economy, channels = analysis.make(spec)
        coverage = model.B_pool(channels, spec["eta"], "full")
        results, details = analysis.analyze(spec, full_output=True)

        legacy_payment = 0.06007532834886355
        _, legacy = model.nash(economy, coverage, h_priv=economy.h - legacy_payment, r0=details["eF"])
        self.assertEqual(legacy["termination"], "two_cycle")
        self.assertFalse(analysis.certified(legacy))
        self.assertGreater(legacy["br_residual"], 1e-6)

        self.assertTrue(results["convV"])
        self.assertLessEqual(results["brV"], 1e-10)
        self.assertGreater(results["rejected_sigma"], 0)
        self.assertGreater(results["vVolSig"], 8.28)
        self.assertLessEqual(results["vVolSig"], results["vFull"])


if __name__ == "__main__":
    unittest.main()
