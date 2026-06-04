"""Tests for board_texture module."""

import pytest
from treys import Card

from src.board_texture import (
    BoardTexture,
    Street,
    Wetness,
    analyze_board,
    board_from_strings,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _cards(*strs: str) -> list[int]:
    return [Card.new(s) for s in strs]


# ---------------------------------------------------------------------------
# Street classification
# ---------------------------------------------------------------------------

class TestStreet:
    def test_flop(self):
        bt = analyze_board(_cards("Ks", "7d", "2h"))
        assert bt.street == Street.FLOP
        assert bt.num_cards == 3

    def test_turn(self):
        bt = analyze_board(_cards("Ks", "7d", "2h", "5c"))
        assert bt.street == Street.TURN
        assert bt.num_cards == 4

    def test_river(self):
        bt = analyze_board(_cards("Ks", "7d", "2h", "5c", "9s"))
        assert bt.street == Street.RIVER
        assert bt.num_cards == 5


# ---------------------------------------------------------------------------
# Board validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_too_few_cards(self):
        with pytest.raises(ValueError, match="3-5"):
            analyze_board(_cards("Ks", "7d"))

    def test_too_many_cards(self):
        with pytest.raises(ValueError, match="3-5"):
            analyze_board(_cards("Ks", "7d", "2h", "5c", "9s", "Ad"))

    def test_empty(self):
        with pytest.raises(ValueError):
            analyze_board([])


# ---------------------------------------------------------------------------
# Dry boards
# ---------------------------------------------------------------------------

class TestDryBoards:
    """Uncoordinated boards with few draws possible."""

    def test_rainbow_ragged_flop(self):
        """Ks 7d 2h — classic dry board."""
        bt = board_from_strings(["Ks", "7d", "2h"])
        assert bt.wetness == Wetness.DRY
        assert not bt.paired
        assert not bt.has_flush_draw
        assert not bt.has_straight_draw

    def test_A_7_2_rainbow(self):
        """As 7c 2d — Ace-high dry."""
        bt = board_from_strings(["As", "7c", "2d"])
        assert bt.wetness == Wetness.DRY
        assert not bt.paired

    def test_Q_6_2_rainbow(self):
        """Qd 6h 2c — disconnected rainbow."""
        bt = board_from_strings(["Qd", "6h", "2c"])
        assert bt.wetness == Wetness.DRY

    def test_K_9_3_rainbow(self):
        """Kh 9s 3d — slightly less dry but still no draws."""
        bt = board_from_strings(["Kh", "9s", "3d"])
        # K-9 gap is too wide for straight draw with only 3 cards
        assert not bt.has_flush_draw
        assert not bt.has_straight_draw
        assert bt.wetness == Wetness.DRY


# ---------------------------------------------------------------------------
# Wet boards
# ---------------------------------------------------------------------------

class TestWetBoards:
    """Boards with straight and/or flush draw potential."""

    def test_connected_flop(self):
        """Ts 9c 8h — three connected, straight draw present."""
        bt = board_from_strings(["Ts", "9c", "8h"])
        assert bt.has_straight_draw
        assert bt.wetness == Wetness.WET

    def test_flush_draw_board(self):
        """Jd Td 8d — three diamonds (monotone) + connected = extremely wet."""
        bt = board_from_strings(["Jd", "Td", "8d"])
        assert bt.has_flush_draw
        # J-T-8 is connected AND monotone → extremely wet
        assert bt.wetness == Wetness.EXTREMELY_WET

    def test_flush_draw_unconnected(self):
        """2d 7d Kd — three diamonds but unconnected ranks → WET (not extremely)."""
        bt = board_from_strings(["2d", "7d", "Kd"])
        assert bt.has_flush_draw
        assert not bt.has_straight_draw
        assert bt.wetness == Wetness.WET

    def test_Jd_Td_8s(self):
        """Jd Td 8s — two diamonds only, no flush draw, but connected."""
        bt = board_from_strings(["Jd", "Td", "8s"])
        assert not bt.has_flush_draw
        assert bt.has_straight_draw  # J-T-8: T-J connected, 8 nearby

    def test_two_tone_connected(self):
        """7h 8h 9c — two hearts + connected = straight draw only (2 hearts, need 3)."""
        # Actually 7h 8h = only 2 hearts. Need 3 for flush draw.
        bt = board_from_strings(["7h", "8h", "9c"])
        assert not bt.has_flush_draw  # only 2 hearts
        assert bt.has_straight_draw   # 7-8-9 connected


# ---------------------------------------------------------------------------
# Extremely wet boards
# ---------------------------------------------------------------------------

class TestExtremelyWetBoards:
    """Boards with both flush and straight draws."""

    def test_monotone_connected(self):
        """Qs Js Ts — monotone spades + connected = extremely wet."""
        bt = board_from_strings(["Qs", "Js", "Ts"])
        assert bt.has_flush_draw
        assert bt.has_straight_draw
        assert bt.wetness == Wetness.EXTREMELY_WET

    def test_four_card_monotone_connected(self):
        """Qs Js Ts 9s — 4-card monotone + connected = extremely wet."""
        bt = board_from_strings(["Qs", "Js", "Ts", "9s"])
        assert bt.has_flush_draw
        assert bt.has_straight_draw
        assert bt.wetness == Wetness.EXTREMELY_WET

    def test_two_tone_connected_three(self):
        """Ts 9s 8s — monotone connected = extremely wet."""
        bt = board_from_strings(["Ts", "9s", "8s"])
        assert bt.wetness == Wetness.EXTREMELY_WET


# ---------------------------------------------------------------------------
# Paired boards
# ---------------------------------------------------------------------------

class TestPairedBoards:

    def test_paired_flop(self):
        """Ks Kd 7h — paired board."""
        bt = board_from_strings(["Ks", "Kd", "7h"])
        assert bt.paired
        assert not bt.has_flush_draw
        assert not bt.has_straight_draw

    def test_trips_board(self):
        """Ks Kd Kh 7c — trips on board (still paired=True)."""
        bt = board_from_strings(["Ks", "Kd", "Kh", "7c"])
        assert bt.paired

    def test_full_house_possible(self):
        """Ks Kd 7h 7c — two pair on board."""
        bt = board_from_strings(["Ks", "Kd", "7h", "7c"])
        assert bt.paired


# ---------------------------------------------------------------------------
# High-cardness
# ---------------------------------------------------------------------------

class TestHighCardness:

    def test_all_low(self):
        """2h 3c 4d — very low board."""
        bt = board_from_strings(["2h", "3c", "4d"])
        assert bt.high_cardness < 0.2

    def test_all_broadway(self):
        """Ts Js Qs — all high cards."""
        bt = board_from_strings(["Ts", "Js", "Qs"])
        # T=8, J=9, Q=10 → avg = 9/12 = 0.75
        assert bt.high_cardness > 0.7

    def test_mixed(self):
        """As 7d 2h — one high, two low."""
        bt = board_from_strings(["As", "7d", "2h"])
        # A=12/12=1.0, 7=5/12≈0.42, 2=0/12=0.0 → avg ≈ 0.47
        assert 0.3 < bt.high_cardness < 0.6


# ---------------------------------------------------------------------------
# board_from_strings convenience
# ---------------------------------------------------------------------------

class TestBoardFromStrings:

    def test_returns_board_texture(self):
        bt = board_from_strings(["Ks", "7d", "2h"])
        assert isinstance(bt, BoardTexture)

    def test_matches_analyze_board(self):
        cards = _cards("Ks", "7d", "2h")
        bt1 = analyze_board(cards)
        bt2 = board_from_strings(["Ks", "7d", "2h"])
        assert bt1 == bt2


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_monotone_dry_ranks(self):
        """2s 5s 9s — monotone but disconnected ranks → still wet (flush draw)."""
        bt = board_from_strings(["2s", "5s", "9s"])
        assert bt.has_flush_draw
        # Should be WET (flush draw) but not EXTREMELY_WET (no straight draw)
        assert bt.wetness == Wetness.WET

    def test_wheel_draw(self):
        """As 2s 3h — A-2-3 connected, wheel straight draw possible."""
        bt = board_from_strings(["As", "2s", "3h"])
        assert bt.has_straight_draw  # A-2-3 forms straight draw

    def test_turn_board_card_count(self):
        bt = board_from_strings(["Ks", "7d", "2h", "5c"])
        assert bt.num_cards == 4
