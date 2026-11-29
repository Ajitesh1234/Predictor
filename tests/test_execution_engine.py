"""Tests for execution_engine.py. No network: Alpaca is replaced by a fake.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import execution_engine as ee  # noqa: E402


class FakeEngine(ee.AlpacaPaperExecutionEngine):
    """Skips the network and records the orders it would have sent."""

    def __init__(self, equity=100_000.0, positions=None, open_orders=(), reject=(), max_position_pct=0.01):
        self.max_position_pct = max_position_pct
        self.equity = equity
        self.positions = dict(positions or {})
        self.open_orders = list(open_orders)
        self.reject = set(reject)
        self.posted = []

    def _request(self, method, path, payload=None):
        if path == "/v2/account":
            return {"id": "fake", "equity": str(self.equity), "buying_power": "1",
                    "trading_blocked": False, "account_blocked": False}
        if path == "/v2/positions":
            return [{"symbol": s, "qty": str(q)} for s, q in self.positions.items()]
        if path.startswith("/v2/orders?status=open"):
            return [{"symbol": s} for s in self.open_orders]
        if path == "/v2/orders":
            if payload["symbol"] in self.reject:
                raise RuntimeError(f"HTTP 422 {payload['symbol']} cannot be sold short")
            self.posted.append(payload)
            return {"id": f"order-{len(self.posted)}"}
        raise AssertionError(f"unexpected request {method} {path}")


GOOD_ENV = {
    "ALPACA_API_KEY": "k",
    "ALPACA_SECRET_KEY": "s",
    "APCA_API_BASE_URL": "https://paper-api.alpaca.markets",
}


class PaperUrlCheck(unittest.TestCase):
    def test_accepts_exact_paper_host(self):
        for url in ["https://paper-api.alpaca.markets", "https://paper-api.alpaca.markets/",
                    "  https://PAPER-API.alpaca.markets  "]:
            self.assertEqual(ee.validate_paper_base_url(url), "https://paper-api.alpaca.markets")

    def test_rejects_anything_else(self):
        bad = [
            "https://api.alpaca.markets",                                  # the live host
            "https://api.alpaca.markets/?x=paper-api.alpaca.markets",       # contains the text only
            "https://api.alpaca.markets/paper-api.alpaca.markets",
            "https://paper-api.alpaca.markets.evil.com",
            "https://evil.com/paper-api.alpaca.markets",
            "https://paper-api.alpaca.markets@evil.com",
            "http://paper-api.alpaca.markets",
            "https://paper-api.alpaca.markets/v2",
            "https://paper-api.alpaca.markets:8443",
            "paper-api.alpaca.markets",
            "",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaises(SystemExit):
                ee.validate_paper_base_url(url)

    def test_config_requires_all_env_vars_and_paper_url(self):
        with mock.patch.dict(os.environ, GOOD_ENV, clear=True):
            self.assertEqual(ee.require_paper_alpaca_config()["base_url"], "https://paper-api.alpaca.markets")
        with mock.patch.dict(os.environ, {**GOOD_ENV, "APCA_API_BASE_URL": "https://api.alpaca.markets"}, clear=True):
            with self.assertRaises(SystemExit):
                ee.require_paper_alpaca_config()
        with mock.patch.dict(os.environ, {"ALPACA_API_KEY": "k"}, clear=True):
            with self.assertRaises(SystemExit):
                ee.require_paper_alpaca_config()

    def test_position_size_guard(self):
        account = {"id": "x", "equity": "1000", "buying_power": "1",
                   "trading_blocked": False, "account_blocked": False}
        with mock.patch.dict(os.environ, GOOD_ENV, clear=True), \
                mock.patch.object(ee.AlpacaPaperExecutionEngine, "_request", return_value=account):
            for bad in (0, -0.01, 0.5, 1.0):
                with self.subTest(pct=bad), self.assertRaises(SystemExit):
                    ee.AlpacaPaperExecutionEngine(max_position_pct=bad)
            ee.AlpacaPaperExecutionEngine(max_position_pct=0.01)  # valid, must not raise


class Rebalance(unittest.TestCase):
    def test_symbol_mapping_and_sizing(self):
        eng = FakeEngine(positions={"BRK.B": 0})
        eng.rebalance_portfolio({"BRK-B": -0.01, "AAA": 0.01}, {"BRK-B": 500.0, "AAA": 50.0})
        sent = {(o["symbol"], o["side"], o["qty"]) for o in eng.posted}
        self.assertIn(("BRK.B", "sell", "2"), sent)    # Yahoo BRK-B sent as BRK.B, $1,000 / $500
        self.assertIn(("AAA", "buy", "20"), sent)      # 1% of $100k at $50

    def test_stranded_positions_are_closed(self):
        eng = FakeEngine(positions={"WBD": -73, "OLD": 10, "AAA": 0})
        eng.rebalance_portfolio({"AAA": 0.01}, {"AAA": 50.0})
        sent = {(o["symbol"], o["side"], o["qty"]) for o in eng.posted}
        self.assertIn(("WBD", "buy", "73"), sent)      # short is covered
        self.assertIn(("OLD", "sell", "10"), sent)     # long is sold

    def test_rejected_order_is_skipped_not_fatal(self):
        eng = FakeEngine(reject={"ES"})
        orders = eng.rebalance_portfolio({"ES": -0.01, "AAA": 0.01}, {"ES": 60.0, "AAA": 50.0})
        failed = [o["symbol"] for o in orders if str(o["action"]).endswith("_failed")]
        self.assertEqual(failed, ["ES"])
        self.assertEqual([o["symbol"] for o in eng.posted], ["AAA"])

    def test_open_orders_are_not_duplicated(self):
        eng = FakeEngine(open_orders=["AAA"])
        orders = eng.rebalance_portfolio({"AAA": 0.01, "BBB": 0.01}, {"AAA": 50.0, "BBB": 50.0})
        self.assertEqual([o["symbol"] for o in eng.posted], ["BBB"])
        self.assertEqual([o["action"] for o in orders if o["symbol"] == "AAA"], ["skipped_open_order"])

    def test_order_count_limit_fails_closed(self):
        eng = FakeEngine(equity=10_000_000.0)
        n = ee.MAX_ORDERS_PER_REBALANCE + 1
        targets = {f"T{i}": 0.01 for i in range(n)}
        prices = {f"T{i}": 10.0 for i in range(n)}
        with self.assertRaises(RuntimeError):
            eng.rebalance_portfolio(targets, prices)
        self.assertEqual(eng.posted, [])

    def test_trade_value_limit_fails_closed(self):
        eng = FakeEngine(positions={"AAA": 1_000_000})   # absurd existing position
        with self.assertRaises(RuntimeError):
            eng.rebalance_portfolio({"AAA": 0.01}, {"AAA": 50.0})
        self.assertEqual(eng.posted, [])

    def test_dry_run_sends_nothing_and_records_are_json_safe(self):
        eng = FakeEngine(positions={"WBD": -73})
        orders = eng.rebalance_portfolio({"AAA": 0.01}, {"AAA": 50.0}, dry_run=True)
        self.assertEqual(eng.posted, [])
        self.assertTrue(any(o.get("reason") == "not_in_target_portfolio" for o in orders))
        json.dumps(orders)

    def test_invalid_price_is_refused(self):
        eng = FakeEngine()
        with self.assertRaises(RuntimeError):
            eng.rebalance_portfolio({"AAA": 0.01}, {"AAA": 0.0})


if __name__ == "__main__":
    unittest.main()
