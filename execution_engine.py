import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

PAPER_HOSTNAME = "paper-api.alpaca.markets"

# Safety limits. A breach raises BEFORE any order is sent (fail closed).
MAX_POSITION_PCT_LIMIT = 0.05      # refuse a per-stock size above 5% of equity
MAX_ORDERS_PER_REBALANCE = 400     # a normal rebalance sends roughly 50-250
MAX_GROSS_TRADE_MULTIPLE = 5.0     # total traded value vs equity (full turnover at 2% sizing is 4x)


def to_alpaca_symbol(ticker: str) -> str:
    """Yahoo uses BRK-B / BF-B; Alpaca uses BRK.B / BF.B."""
    return ticker.replace("-", ".")


@dataclass(frozen=True)
class AlpacaAccountSnapshot:
    account_id: str
    equity: float
    buying_power: float
    trading_blocked: bool
    account_blocked: bool


def validate_paper_base_url(url: str) -> str:
    """Return the canonical paper base URL or exit.

    Requires https and exactly the hostname paper-api.alpaca.markets, with no
    credentials, port, path, query or fragment. A substring match is not enough:
    a live-host URL can contain the paper hostname as text.
    """
    raw = (url or "").strip()
    try:
        parsed = urlparse(raw)
        port = parsed.port
    except ValueError:
        parsed, port = None, None
    ok = (
        parsed is not None
        and parsed.scheme == "https"
        and parsed.hostname == PAPER_HOSTNAME
        and parsed.username is None
        and parsed.password is None
        and port is None
        and parsed.path in ("", "/")
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
    )
    if not ok:
        message = (
            "ALPACA PAPER SAFETY ERROR: APCA_API_BASE_URL must be exactly "
            f"https://{PAPER_HOSTNAME} (no path, port or credentials); got {raw!r}"
        )
        logger.critical(message)
        raise SystemExit(message)
    return f"https://{PAPER_HOSTNAME}"


def require_paper_alpaca_config() -> dict[str, str]:
    api_key = os.environ.get("ALPACA_API_KEY")
    secret_key = os.environ.get("ALPACA_SECRET_KEY")
    base_url = os.environ.get("APCA_API_BASE_URL")

    missing = [
        name for name, value in {
            "ALPACA_API_KEY": api_key,
            "ALPACA_SECRET_KEY": secret_key,
            "APCA_API_BASE_URL": base_url,
        }.items()
        if not value
    ]
    if missing:
        message = f"ALPACA PAPER SAFETY ERROR: missing env vars: {', '.join(missing)}"
        logger.critical(message)
        raise SystemExit(message)

    return {
        "api_key": api_key,
        "secret_key": secret_key,
        "base_url": validate_paper_base_url(base_url),
    }


class AlpacaPaperExecutionEngine:
    def __init__(self, total_capital: float | None = None, max_position_pct: float = 0.02):
        config = require_paper_alpaca_config()
        if not (0 < max_position_pct <= MAX_POSITION_PCT_LIMIT):
            message = (
                f"SAFETY ERROR: max_position_pct must be in (0, {MAX_POSITION_PCT_LIMIT}]; "
                f"got {max_position_pct}"
            )
            logger.critical(message)
            raise SystemExit(message)
        self.api_key = config["api_key"]
        self.secret_key = config["secret_key"]
        self.base_url = config["base_url"]
        self.total_capital = total_capital
        self.max_position_pct = max_position_pct
        self.account = self.get_account()
        self._print_account_mode()

    def _print_account_mode(self):
        print("=" * 72)
        print("ALPACA CONNECTION MODE: PAPER")
        print(f"APCA_API_BASE_URL: {self.base_url}")
        print(f"Account ID: {self.account.account_id}")
        print(f"Paper Equity: ${self.account.equity:,.2f}")
        print("=" * 72)

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict | list:
        url = f"{self.base_url}{path}"
        body = None
        headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Accept": "application/json",
        }
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response_body = response.read()
                if not response_body:
                    return {}
                return json.loads(response_body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            message = f"Alpaca paper API {method} {path} failed: HTTP {exc.code} {error_body}"
            logger.error(message)
            raise RuntimeError(message) from exc
        except Exception:
            logger.exception("Alpaca paper API %s %s failed", method, path)
            raise

    def get_account(self) -> AlpacaAccountSnapshot:
        payload = self._request("GET", "/v2/account")
        return AlpacaAccountSnapshot(
            account_id=str(payload["id"]),
            equity=float(payload["equity"]),
            buying_power=float(payload["buying_power"]),
            trading_blocked=bool(payload.get("trading_blocked", False)),
            account_blocked=bool(payload.get("account_blocked", False)),
        )

    def get_positions(self) -> dict[str, float]:
        positions = self._request("GET", "/v2/positions")
        return {str(position["symbol"]): float(position["qty"]) for position in positions}

    def get_open_order_symbols(self) -> set[str]:
        """Symbols that already have an open (unfilled) order, e.g. queued after hours."""
        orders = self._request("GET", "/v2/orders?status=open&limit=500")
        if not isinstance(orders, list):
            return set()
        return {str(order["symbol"]) for order in orders}

    def submit_market_order(self, symbol: str, quantity: int, side: str) -> dict:
        if quantity <= 0:
            raise ValueError(f"Order quantity must be positive for {symbol}: {quantity}")
        if side not in {"buy", "sell"}:
            raise ValueError(f"Unsupported Alpaca order side for {symbol}: {side}")

        payload = {
            "symbol": symbol,
            "qty": str(quantity),
            "side": side,
            "type": "market",
            "time_in_force": "day",
        }
        order = self._request("POST", "/v2/orders", payload)
        print(f"[PAPER ORDER] {side.upper()} {quantity} {symbol} -> id={order.get('id')}")
        return order

    def _build_plan(self, target_weights, current_prices, positions, equity, max_position_value, dry_run):
        """Work out every trade first, without sending anything."""
        plan = []
        for ticker, target_weight in target_weights.items():
            current_price = current_prices[ticker]
            if current_price <= 0:
                raise RuntimeError(f"Invalid current price for {ticker}: {current_price}")

            capped_target_value = max(
                -max_position_value,
                min(equity * target_weight, max_position_value),
            )
            target_shares = int(capped_target_value / current_price)
            alpaca_symbol = to_alpaca_symbol(ticker)
            current_shares = int(positions.get(alpaca_symbol, 0.0))
            shares_delta = target_shares - current_shares
            plan.append({
                "label": ticker,
                "symbol": alpaca_symbol,
                "delta": shares_delta,
                "price": current_price,
                "orphan": False,
                "event": {
                    "symbol": ticker,
                    "target_weight": target_weight,
                    "capped_target_value": capped_target_value,
                    "current_price": current_price,
                    "current_shares": current_shares,
                    "target_shares": target_shares,
                    "shares_delta": shares_delta,
                    "dry_run": dry_run,
                },
            })

        # Positions that are not in the target portfolio (for example a stock that
        # dropped out of the universe) are closed, so nothing is left stranded.
        target_symbols = {to_alpaca_symbol(t) for t in target_weights}
        for symbol, qty in positions.items():
            shares = int(qty)
            if symbol in target_symbols or shares == 0:
                continue
            plan.append({
                "label": symbol,
                "symbol": symbol,
                "delta": -shares,
                "price": None,
                "orphan": True,
                "event": {
                    "symbol": symbol,
                    "target_weight": 0.0,
                    "capped_target_value": 0.0,
                    "current_price": None,
                    "current_shares": shares,
                    "target_shares": 0,
                    "shares_delta": -shares,
                    "dry_run": dry_run,
                    "reason": "not_in_target_portfolio",
                },
            })
        return plan

    def _check_safety_limits(self, plan, equity):
        trades = [p for p in plan if p["delta"] != 0]
        if len(trades) > MAX_ORDERS_PER_REBALANCE:
            message = (
                f"SAFETY LIMIT: {len(trades)} orders planned, limit is {MAX_ORDERS_PER_REBALANCE}. "
                "No orders were sent."
            )
            logger.critical(message)
            raise RuntimeError(message)
        gross = sum(abs(p["delta"]) * p["price"] for p in trades if p["price"] is not None)
        if gross > MAX_GROSS_TRADE_MULTIPLE * equity:
            message = (
                f"SAFETY LIMIT: planned trades of ${gross:,.0f} exceed {MAX_GROSS_TRADE_MULTIPLE:.0f}x "
                f"equity (${equity:,.0f}). No orders were sent."
            )
            logger.critical(message)
            raise RuntimeError(message)

    def rebalance_portfolio(
        self,
        target_weights: Dict[str, float],
        current_prices: Dict[str, float],
        dry_run: bool = False,
    ) -> list[dict]:
        account = self.get_account()
        if account.account_blocked or account.trading_blocked:
            message = "Alpaca paper account is blocked or trading-blocked; refusing orders."
            logger.error(message)
            raise RuntimeError(message)

        positions = self.get_positions()
        open_symbols = self.get_open_order_symbols()
        max_position_value = account.equity * self.max_position_pct

        print("[+] Initiating Alpaca PAPER portfolio rebalance...")
        print(f"[+] Equity=${account.equity:,.2f}; hard per-position cap=${max_position_value:,.2f}")

        plan = self._build_plan(
            target_weights, current_prices, positions, account.equity, max_position_value, dry_run
        )
        self._check_safety_limits(plan, account.equity)  # raises before any order is sent
        if open_symbols:
            print(f"[+] {len(open_symbols)} symbols already have open orders and will be skipped.")

        orders = []
        for item in plan:
            event, label, symbol = item["event"], item["label"], item["symbol"]
            delta = item["delta"]

            if delta == 0:
                print(f"[HOLD] {label}: current={event['current_shares']}, target={event['target_shares']}")
                orders.append({**event, "action": "hold"})
                continue

            side = "buy" if delta > 0 else "sell"  # for a stranded position: sell closes a long, buy covers a short
            quantity = abs(delta)

            if symbol in open_symbols:
                print(f"[SKIP OPEN ORDER] {side.upper()} {quantity} {label}: an order is already open")
                orders.append({**event, "action": "skipped_open_order", "order": None})
                continue

            if dry_run:
                if item["orphan"]:
                    print(f"[DRY CLOSE] {side.upper()} {quantity} {label} (not in target portfolio)")
                else:
                    print(f"[DRY PAPER ORDER] {side.upper()} {quantity} {label} @ ~${item['price']:.2f}")
                orders.append({**event, "action": side, "order": None})
                continue

            try:
                order = self.submit_market_order(symbol, quantity, side)
                orders.append({**event, "action": side, "order": order})
            except RuntimeError as exc:
                tag = "SKIPPED CLOSE" if item["orphan"] else "SKIPPED ORDER"
                print(f"[{tag}] {side.upper()} {quantity} {label} -> {exc}")
                orders.append({**event, "action": f"{side}_failed", "order": None, "error": str(exc)})

        return orders
