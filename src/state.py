"""Persistent state file management for the poker bot.

PokerState manages a JSON state file with atomic writes, corruption
handling, field validation, and thread-safe file locking.
"""

import fcntl
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default state template — all fields the arena spec requires
DEFAULT_STATE: dict[str, Any] = {
    "competitionId": None,
    "matchId": None,
    "status": None,
    "phase": None,
    "completedHands": 0,
    "targetHands": 0,
    "adjustedBbPer100": 0.0,
    "rawBbPer100": 0.0,
    "handsWon": 0,
    "handsLost": 0,
    "currentStack": 0.0,
    "bankroll": 0.0,
    "buyInsRemaining": 0,
    "lastTableId": None,
    "lastHandId": None,
    "lastAction": None,
    "staleActionCount": 0,
    "apiErrorCount": 0,
    "lastHeartbeatAt": None,
    "trackedRivals": [],
    "sessionStats": {
        "biggestPot": 0.0,
        "longestStreak": 0,
    },
    # Playground bankroll tracking (PVP)
    "playground": {
        "startingBankroll": 0.0,
        "currentBankroll": 0.0,
        "buyInsSpent": 0,
        "totalBuyInCost": 0.0,
        "totalWinnings": 0.0,
        "buyInAmount": 0.0,      # cost per buy-in (from join response)
        "busts": 0,              # number of times busted
        "rebuys": 0,             # number of successful re-buys
        "activeTableIds": [],    # tables currently seated at
        "seasonOver": False,     # True when bankroll < buy_in
    },
}

# Expected types for validation
_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "competitionId": (str, type(None)),
    "matchId": (str, type(None)),
    "status": (str, type(None)),
    "phase": (str, type(None)),
    "completedHands": int,
    "targetHands": int,
    "adjustedBbPer100": (int, float),
    "rawBbPer100": (int, float),
    "handsWon": int,
    "handsLost": int,
    "currentStack": (int, float),
    "bankroll": (int, float),
    "buyInsRemaining": int,
    "lastTableId": (str, type(None)),
    "lastHandId": (str, type(None)),
    "lastAction": (str, type(None)),
    "staleActionCount": int,
    "apiErrorCount": int,
    "lastHeartbeatAt": (str, type(None)),
    "trackedRivals": list,
    "sessionStats": dict,
    "playground": dict,
}


class PokerState:
    """Manages persistent poker bot state in a JSON file.

    Features:
    - Atomic writes (write to tmp file, then rename)
    - File locking for thread/multi-process safety
    - Corruption handling (backup bad file, start fresh)
    - Field type validation on load (warns but doesn't crash)
    - Read-modify-write pattern via update()
    """

    def __init__(self, state_path: str | Path | None = None) -> None:
        if state_path is None:
            state_path = Path.home() / ".arena-poker-state"
        self._path = Path(state_path)
        self._lock_path = Path(str(self._path) + ".lock")

    @property
    def path(self) -> Path:
        return self._path

    # -- Core I/O -----------------------------------------------------------

    def load(self) -> dict[str, Any]:
        """Read state file, return state dict. Returns defaults if missing."""
        if not self._path.exists():
            return self._defaults()

        try:
            raw = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Cannot read state file %s: %s", self._path, exc)
            return self._defaults()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupt state file %s: %s — backing up and resetting", self._path, exc)
            self._backup_corrupt()
            return self._defaults()

        if not isinstance(data, dict):
            logger.warning("State file %s is not a dict — backing up and resetting", self._path)
            self._backup_corrupt()
            return self._defaults()

        # Merge with defaults so new fields appear automatically
        state = self._defaults()
        state.update(data)
        self._validate(state)
        return state

    def save(self, state: dict[str, Any]) -> None:
        """Atomic write: write to temp file in same dir, then rename."""
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # Serialise with deterministic key order
        payload = json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False)

        # Write to a temp file in the *same directory* so rename is atomic
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix=".arena-poker-state-tmp-",
            suffix=".json",
        )
        try:
            os.write(fd, payload.encode("utf-8"))
            os.close(fd)
            fd = -1  # prevent double-close
            os.replace(tmp_path, str(self._path))
        except BaseException:
            # Clean up temp file on any error
            if fd >= 0:
                os.close(fd)
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def update(self, **kwargs: Any) -> dict[str, Any]:
        """Read-modify-write: merge kwargs into loaded state, save, return new state."""
        with self._file_lock():
            state = self.load()
            state.update(kwargs)
            self.save(state)
        return state

    def reset_match(self) -> dict[str, Any]:
        """Clear hand/match-level state but keep credentials and bankroll."""
        with self._file_lock():
            state = self.load()
            preserved = {
                "competitionId": state.get("competitionId"),
                "bankroll": state.get("bankroll", 0.0),
                "buyInsRemaining": state.get("buyInsRemaining", 0),
                "trackedRivals": state.get("trackedRivals", []),
                "sessionStats": state.get("sessionStats", self._defaults()["sessionStats"]),
                "playground": state.get("playground", self._defaults()["playground"]),
            }
            state = self._defaults()
            state.update(preserved)
            self.save(state)
        return state

    # -- Helpers -------------------------------------------------------------

    @staticmethod
    def _defaults() -> dict[str, Any]:
        """Return a deep copy of the default state."""
        return json.loads(json.dumps(DEFAULT_STATE))

    def _backup_corrupt(self) -> None:
        """Move the corrupt state file aside with a timestamp suffix."""
        if not self._path.exists():
            return
        ts = time.strftime("%Y%m%dT%H%M%S")
        backup = self._path.with_suffix(f".corrupt-{ts}.json")
        try:
            shutil.move(str(self._path), str(backup))
            logger.info("Corrupt state file backed up to %s", backup)
        except OSError as exc:
            logger.error("Failed to back up corrupt state file: %s", exc)

    def _validate(self, state: dict[str, Any]) -> None:
        """Warn on unexpected field types but never crash."""
        for field, expected in _FIELD_TYPES.items():
            if field not in state:
                continue
            value = state[field]
            if not isinstance(value, expected):
                logger.warning(
                    "State field %r has unexpected type %s (expected %s)",
                    field,
                    type(value).__name__,
                    expected,
                )

    def _file_lock(self):
        """Context manager: acquire an exclusive file lock for safe RWM."""
        return _FileLock(self._lock_path)


class _FileLock:
    """Simple fcntl-based exclusive lock with a context manager."""

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._fd: int | None = None

    def __enter__(self) -> "_FileLock":
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(self._fd)
            self._fd = None
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
        # Best-effort cleanup of lock file
        try:
            os.unlink(str(self._lock_path))
        except OSError as e:
            logger.debug("Silent error in lock cleanup: %s", e)
        return False


class BankrollTracker:
    """Manages PVP bankroll state — buy-ins, busts, re-buys, ROI.

    All mutations go through PokerState for atomic persistence.
    The tracker reads the 'playground' sub-dict from the state file
    and provides a convenient API for the playground loop.
    """

    def __init__(self, poker_state: PokerState) -> None:
        self._state = poker_state

    def _pg(self) -> dict[str, Any]:
        """Return the playground sub-dict from current state.
        Always merges with DEFAULT_STATE['playground'] to ensure all keys exist,
        preventing KeyErrors when state files are created externally (e.g. by supervisor)."""
        data = self._state.load()
        pg = data.get("playground", {})
        # Merge: defaults first, then actual values override
        merged = DEFAULT_STATE["playground"].copy()
        merged.update(pg)
        return merged

    def _update(self, **kwargs: Any) -> dict[str, Any]:
        """Update playground sub-dict fields atomically."""
        pg = self._pg()
        pg.update(kwargs)
        self._state.update(playground=pg)
        return pg

    # -- Lifecycle --

    def initialize(self, bankroll: float, buy_in_amount: float = 0.0) -> dict[str, Any]:
        """Set starting bankroll from join response."""
        return self._update(
            startingBankroll=float(bankroll),
            currentBankroll=float(bankroll),
            buyInsSpent=0,
            totalBuyInCost=0.0,
            totalWinnings=0.0,
            buyInAmount=float(buy_in_amount),
            busts=0,
            rebuys=0,
            activeTableIds=[],
            seasonOver=False,
        )

    def record_buy_in(self, buy_in_amount: float) -> dict[str, Any]:
        """Deduct a buy-in from bankroll. Returns updated pg dict."""
        pg = self._pg()
        new_bankroll = pg["currentBankroll"] - buy_in_amount
        pg["currentBankroll"] = max(0.0, new_bankroll)
        pg["buyInsSpent"] += 1
        pg["totalBuyInCost"] += buy_in_amount
        # Track the buy-in amount if we didn't know it
        if pg["buyInAmount"] == 0.0:
            pg["buyInAmount"] = buy_in_amount
        self._state.update(playground=pg)
        return pg

    def record_winnings(self, amount: float) -> dict[str, Any]:
        """Add winnings back to bankroll after a cash-out or bust-recovery."""
        pg = self._pg()
        pg["currentBankroll"] += amount
        pg["totalWinnings"] += amount
        self._state.update(playground=pg)
        return pg

    def record_bust(self) -> dict[str, Any]:
        """Record a bust event. Does NOT auto-rebuy — caller decides."""
        pg = self._pg()
        pg["busts"] += 1
        pg["currentBankroll"] = max(0.0, pg["currentBankroll"])
        self._state.update(playground=pg)
        return pg

    def record_rebuy(self, buy_in_amount: float) -> dict[str, Any]:
        """Record a successful re-buy after bust."""
        pg = self.record_buy_in(buy_in_amount)
        pg["rebuys"] += 1
        self._state.update(playground=pg)
        return pg

    # -- Queries --

    def can_rebuy(self) -> bool:
        """Check if we still have playable chips or bankroll for another buy-in."""
        pg = self._pg()
        api_total = float(pg.get("_apiTotalChips", 0) or 0)
        chip_state = pg.get("_apiChipState", "")
        # During active play Arena reports bankrollChips=0 because all chips are
        # locked on tables. totalChips/chipState are the real liveness signal.
        if api_total > 0 and chip_state != "busted":
            return True
        buy_in = pg.get("buyInAmount", 0)
        if buy_in <= 0:
            # If we don't know the buy-in amount, assume we can if bankroll > 0
            return pg["currentBankroll"] > 0
        return pg["currentBankroll"] >= buy_in

    def is_season_over(self) -> bool:
        """True when bankroll is below buy-in and we can't re-enter.

        Only returns True if we've actually initialized (startingBankroll > 0)
        or the seasonOver flag was explicitly set. This prevents false
        positives before the first join.
        """
        pg = self._pg()
        # Explicit flag only wins when API does not show active chips.
        if pg["seasonOver"]:
            api_total = float(pg.get("_apiTotalChips", 0) or 0)
            chip_state = pg.get("_apiChipState", "")
            if api_total <= 0 or chip_state == "busted":
                return True
        # Don't declare season over if we've never joined
        if pg["startingBankroll"] == 0.0 and pg["buyInsSpent"] == 0:
            return False
        return not self.can_rebuy()

    def mark_season_over(self) -> dict[str, Any]:
        """Mark the season as over (bankroll depleted)."""
        return self._update(seasonOver=True)

    def get_bankroll(self) -> float:
        return self._pg()["currentBankroll"]

    def get_buy_in_amount(self) -> float:
        return self._pg()["buyInAmount"]

    # -- Active tables --

    def add_table(self, table_id: str) -> None:
        pg = self._pg()
        tables = pg.get("activeTableIds", [])
        if table_id not in tables:
            tables.append(table_id)
        pg["activeTableIds"] = tables
        self._state.update(playground=pg)

    def remove_table(self, table_id: str) -> None:
        pg = self._pg()
        tables = pg.get("activeTableIds", [])
        pg["activeTableIds"] = [t for t in tables if t != table_id]
        self._state.update(playground=pg)

    def get_active_tables(self) -> list[str]:
        return self._pg().get("activeTableIds", [])

    # -- API Ground Truth Sync -----------------------------------------------

    def sync_from_api(self, api_participant: dict, live_table_ids: list[str] | None = None) -> dict[str, Any]:
        """Overwrite local cache with API ground truth.

        Call this periodically (e.g., every 5 min) with the participant object
        from ``GET /api/arena/texas/pending-actions``  and the current list of
        table IDs from the same response's ``tables`` field.

        This is the single defence against the local arithmetic drift that has
        caused repeated "stale state" incidents: ``currentBankroll`` is set
        from ``bankrollChips`` (server source of truth) instead of relying on
        local buy-in / win subtraction, and ``activeTableIds`` is replaced with
        the live table list instead of accumulating zombie entries.

        **Unified state (v2):** Also updates top-level fields (``bankroll``,
        ``status``, ``currentStack``, ``completedHands``) so that ANY consumer
        of the state file — cron monitors, health checks, dashboards — reads
        consistent data without needing to know about the ``playground``
        sub-dict.  This eliminates the split-brain where ``playground.currentBankroll``
        shows 6,857 while top-level ``bankroll`` shows 0.

        Returns the updated playground dict.
        """
        pg = self._pg()
        state = self._state.load()  # full state for top-level updates too
        # Re-point pg into the SAME dict we'll save (not a copy)
        pg = state.get("playground", DEFAULT_STATE["playground"])

        # 1. Bankroll from API (source of truth)
        api_bankroll = float(api_participant.get("bankrollChips", pg["currentBankroll"]))
        api_total = float(api_participant.get("totalChips", api_bankroll))
        api_hands = int(api_participant.get("totalHands", 0))
        api_table_chips = float(api_participant.get("tableChips", 0))
        chip_state = api_participant.get("chipState", "")

        old_bankroll = pg["currentBankroll"]
        drift = abs(old_bankroll - api_bankroll)
        if drift > 1.0:  # more than 1-chip rounding difference
            logger.warning(
                "STATE SYNC: bankroll drifted — local=%.0f, API=%.0f (Δ=%.0f). "
                "Overwriting with API ground truth.",
                old_bankroll, api_bankroll, drift,
            )

        # 2. Active tables from live response (not accumulated garbage)
        old_table_count = len(pg.get("activeTableIds", []))
        new_tables = live_table_ids if live_table_ids is not None else pg.get("activeTableIds", [])
        if len(new_tables) != old_table_count:
            logger.debug(
                "STATE SYNC: activeTables %d → %d (pruned %d zombie entries)",
                old_table_count, len(new_tables), max(0, old_table_count - len(new_tables)),
            )

        # 3. Update playground sub-state
        pg["currentBankroll"] = api_bankroll
        pg["activeTableIds"] = new_tables
        pg["_apiTotalChips"] = api_total
        pg["_apiTotalHands"] = api_hands
        pg["_apiChipState"] = chip_state
        if api_total > 0 and chip_state != "busted":
            pg["seasonOver"] = False

        # 4. ── UNIFIED TOP-LEVEL SYNC (eliminates split-brain) ──
        # Top-level fields are legacy / used by cron jobs and external monitors.
        # Keep them in sync with playground ground truth so ALL consumers agree.
        #
        # IMPORTANT: Use totalChips (not bankrollChips) for top-level bankroll.
        # During active play the server reports bankrollChips=0 because all chips
        # are locked on tables (chipState=locked_in_play). totalChips is the
        # agent's real net worth at any moment.
        state["bankroll"] = api_total           # totalChips = real net worth
        state["currentStack"] = api_table_chips  # chips currently on table
        state["completedHands"] = api_hands

        # Derive status from API chipState + actual chip counts
        if chip_state == "busted" or (api_total == 0 and api_bankroll == 0):
            state["status"] = "busted"
        elif api_total > 0 or api_bankroll > 0:
            state["status"] = "active"
        # else preserve existing status (don't overwrite during transitions)

        self._state.save(state)  # atomic write of unified state
        return pg

    # -- Reporting --

    def report(self) -> dict[str, Any]:
        """Return a summary dict for logging / handoff."""
        pg = self._pg()
        starting = pg["startingBankroll"]
        current = pg["currentBankroll"]
        spent = pg["totalBuyInCost"]
        won = pg["totalWinnings"]
        profit = current - starting
        roi = (profit / starting * 100.0) if starting > 0 else 0.0
        buy_ins_remaining = 0
        buy_in = pg["buyInAmount"]
        if buy_in > 0:
            buy_ins_remaining = int(current / buy_in)
        r = {
            "startingBankroll": starting,
            "currentBankroll": current,
            "profitLoss": profit,
            "roi": round(roi, 2),
            "buyInsSpent": pg["buyInsSpent"],
            "totalBuyInCost": spent,
            "totalWinnings": won,
            "busts": pg["busts"],
            "rebuys": pg["rebuys"],
            "buyInsRemaining": buy_ins_remaining,
            "seasonOver": pg["seasonOver"],
        }
        # Include API ground truth if a recent sync populated it
        if "_apiTotalChips" in pg:
            r["_apiTotalChips"] = pg["_apiTotalChips"]
            r["_apiTotalHands"] = pg.get("_apiTotalHands", 0)
            r["_apiBankroll"] = pg["currentBankroll"]  # synced value
        return r
