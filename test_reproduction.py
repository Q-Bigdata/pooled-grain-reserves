import unittest
from unittest.mock import patch

import numpy as np

import reserve_model as model
import run_all as analysis


class SideStockRegression(unittest.TestCase):
    def test_partner_saturation_can_reverse_marginal_test(self):
        eco = model.Economy([1., .35], [.5, .5], [1., .35], [1., 360/7],
                            [1/14, 213/98], [2., 50.], 1.)
        e = np.array([.1, .3])
        pool, national = np.eye(2), np.ones((2, 2))
        marginal = eco.h[0] + eco.c[0] * e[0] - (
            .5 + eco.K[0] @ (eco.m - e) + (eco.K @ national)[0, 0] * .9)
        self.assertGreater(marginal, 0.)
        gains = analysis.side_stock_gains(eco, e, pool, national)
        self.assertGreaterEqual(gains[0], 33/560 - 1e-12)


class UniformPaymentRegression(unittest.TestCase):
    def test_channel_payment_search_can_cross_zero_pledge_plateau(self):
        results = analysis.analyze(analysis.BASE)
        self.assertAlmostEqual(results["sigma_u_chan"], 0.01787, places=4)
        self.assertAlmostEqual(results["vVolSigChan"], 0.63204, places=4)
        self.assertLessEqual(results["brVChan"], 1e-10)

    def test_eight_economy_payments(self):
        results, detail = analysis.analyze(dict(analysis.BASE, members="all8"), full_output=True)
        args = detail["eco"], detail["Bf"]
        fixed = 0.06709947292116718
        _, info, value = analysis.payment_trial(*args, fixed, detail["eF"])
        self.assertEqual(info["termination"], "two_cycle")
        self.assertEqual(results["payment_stop"], "two_cycle")
        self.assertTrue(info["epsilon_pass"])
        self.assertAlmostEqual(info["max_gain_usd"], 0.5394, places=3)
        self.assertLessEqual(results["max_gain_usd"], 1.0)
        self.assertAlmostEqual(results["sigma_u"], 0.06007, places=4)
        self.assertAlmostEqual(100 * results["vVolSig"] / results["vFull"], 95.2, places=1)
        for v in (value, info["high_value"]):
            for best in (results["vVolSig"], results["vVolSig_high"]):
                self.assertAlmostEqual(100 * (1 - v / best), 1.0, places=1)

    def test_both_cycle_endpoints_must_pass(self):
        eco, W = analysis.make(dict(analysis.BASE, members="all8"))
        coverage = model.B_pool(W, 0.5, "full")
        with patch.object(analysis, "EPSILON_USD", 0.2):
            _, info, value = analysis.payment_trial(eco, coverage, 0.06709947292116718)
            self.assertFalse(info["epsilon_pass"])
            self.assertIsNone(value)

    def test_deviation_gains_against_independent_best_responses(self):
        for alpha in (0.0, 0.25):
            eco, W = analysis.make(dict(analysis.BASE, members="all8", alpha=alpha))
            B = model.B_pool(W, 0.5, "full")
            r = np.linspace(0.01, 0.12, eco.N)
            hp = eco.h - 0.06
            costs = eco.member_costs(r, B, h_priv=hp)[0]
            for i, gain in enumerate(analysis.deviation_gains(eco, B, r, 0.06)):
                t = model.best_response(eco, i, r, B, eco.c, hp)
                best = model._own_cost(eco, i, t, r, B, eco.c, hp)
                self.assertAlmostEqual(gain, (costs[i] - best) * analysis.PRICE * 1e6, places=5)

    def test_negative_private_holding_cost_upper_piece(self):
        eco, W = analysis.make(dict(analysis.BASE, members="all8"))
        B = model.B_pool(W, 0.5, "full")
        sigma = 0.40
        r, info = model.nash(eco, B, h_priv=eco.h - sigma, maxit=500)
        self.assertTrue(info["converged"])
        self.assertLessEqual(info["br_residual"], 1e-10)
        gains = analysis.deviation_gains(eco, B, r, sigma)
        self.assertLessEqual(gains.max(), 1e-6)

    def test_logit_channel_and_reach_share(self):
        lg = analysis.logit_check(analysis.BASE)
        self.assertAlmostEqual(lg["vNE"], 0.1767, places=4)
        self.assertAlmostEqual(lg["vSO"], 0.1831, places=4)
        self.assertAlmostEqual(lg["vChan"], 0.5415, places=4)
        self.assertAlmostEqual(lg["vFull"], 4.3837, places=4)
        self.assertAlmostEqual(100 * lg["reach_share"], 91.3, places=1)


if __name__ == "__main__":
    unittest.main()
