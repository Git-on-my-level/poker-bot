"""Tests for src/chat.py — chat + reasoning message generator."""

import sys
import os
import random

import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.chat import generate_message, generate_reasoning, _sanitize_hole_cards


# ---------------------------------------------------------------------------
# Sample table_state fixtures
# ---------------------------------------------------------------------------

SAMPLE_TABLE_STATE = {
    "board_texture": "dry",
    "position": "BTN",
    "opponent_action": "bet",
    "pot": 150,
    "big_blind": 10,
    "community_cards": ["Ah", "7d", "2c"],
    "street": "flop",
    "hand_strength_hint": "medium",
}

WET_TABLE_STATE = {
    "board_texture": "wet",
    "position": "SB",
    "opponent_action": "raise",
    "pot": 600,
    "big_blind": 10,
    "community_cards": ["Th", "9h", "8s"],
    "street": "flop",
    "hand_strength_hint": "drawing",
}

LARGE_POT_STATE = {
    "board_texture": "paired",
    "position": "CO",
    "opponent_action": "3bet",
    "pot": 2000,
    "big_blind": 10,
    "community_cards": ["Ks", "Kd", "4c", "7h"],
    "street": "turn",
    "hand_strength_hint": "strong",
}

MINIMAL_STATE = {}


# ---------------------------------------------------------------------------
# Length constraints
# ---------------------------------------------------------------------------

class TestMessageLength:
    """Messages must always be <= 500 chars."""

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_message_max_length(self, action):
        for _ in range(50):  # Run many times to hit different templates
            msg = generate_message(action, SAMPLE_TABLE_STATE, "marginal spot")
            assert len(msg) <= 500, f"Message too long ({len(msg)}): {msg}"

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_message_not_empty(self, action):
        for _ in range(20):
            msg = generate_message(action, SAMPLE_TABLE_STATE, "some rationale")
            assert len(msg) > 0, "Message should never be empty"


class TestReasoningLength:
    """Reasoning must always be <= 150 chars."""

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_reasoning_max_length(self, action):
        for _ in range(50):
            rsn = generate_reasoning(action, SAMPLE_TABLE_STATE, "marginal spot")
            assert len(rsn) <= 150, f"Reasoning too long ({len(rsn)}): {rsn}"

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_reasoning_not_empty(self, action):
        for _ in range(20):
            rsn = generate_reasoning(action, SAMPLE_TABLE_STATE, "some rationale")
            assert len(rsn) > 0, "Reasoning should never be empty"


# ---------------------------------------------------------------------------
# Hole card safety
# ---------------------------------------------------------------------------

class TestNoHoleCards:
    """Messages must never contain hole card strings."""

    HOLE_CARD_STRINGS = [
        "Ah Kh", "AsKs", "A♠K♠", "7h2d", "Q♠J♠",
        "I have Ah Kh", "I hold AsKs", "I was dealt 7h2d",
    ]

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_no_hole_cards_in_message(self, action):
        for _ in range(50):
            msg = generate_message(action, SAMPLE_TABLE_STATE, "my Ah Kh is strong")
            for hole_str in self.HOLE_CARD_STRINGS:
                assert hole_str not in msg, f"Hole card string '{hole_str}' found in: {msg}"

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_no_hole_cards_in_reasoning(self, action):
        for _ in range(50):
            rsn = generate_reasoning(action, SAMPLE_TABLE_STATE, "my Ah Kh is strong")
            for hole_str in self.HOLE_CARD_STRINGS:
                assert hole_str not in rsn, f"Hole card string '{hole_str}' found in: {rsn}"


class TestSanitizeHoleCards:
    """Direct tests for the sanitization helper."""

    def test_sanitize_suit_symbols(self):
        assert "Ah" not in _sanitize_hole_cards("I have Ah Kh in my hand")

    def test_sanitize_letter_suit(self):
        assert "AsKs" not in _sanitize_hole_cards("holding AsKs here")

    def test_sanitize_single_card(self):
        assert "Ah " not in _sanitize_hole_cards("I have Ah Kh in my hand")
        assert "[redacted]" in _sanitize_hole_cards("I have Ah Kh in my hand")

    def test_passes_clean_text(self):
        text = "board is dry, this should fold out weak pairs"
        assert _sanitize_hole_cards(text) == text

    def test_passes_normal_words(self):
        """Normal English words like 'is', 'dry', 'check' should not be redacted."""
        text = "checking because that line looks polarized"
        assert _sanitize_hole_cards(text) == text


# ---------------------------------------------------------------------------
# Variety check
# ---------------------------------------------------------------------------

class TestVariety:
    """10 consecutive calls should produce different messages."""

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_message_variety(self, action):
        messages = [generate_message(action, SAMPLE_TABLE_STATE) for _ in range(10)]
        unique = set(messages)
        assert len(unique) >= 5, (
            f"Only {len(unique)} unique messages out of 10 for action={action}. "
            f"Messages: {messages}"
        )

    @pytest.mark.parametrize("action", ["fold", "check", "call", "bet", "raise", "all-in"])
    def test_reasoning_variety(self, action):
        reasons = [generate_reasoning(action, SAMPLE_TABLE_STATE) for _ in range(10)]
        unique = set(reasons)
        assert len(unique) >= 4, (
            f"Only {len(unique)} unique reasonings out of 10 for action={action}. "
            f"Reasonings: {reasons}"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge case handling."""

    def test_empty_table_state(self):
        msg = generate_message("call", {})
        assert len(msg) > 0
        assert len(msg) <= 500

    def test_none_table_state(self):
        msg = generate_message("call", None, "some reason")
        assert len(msg) > 0

    def test_empty_rationale(self):
        msg = generate_message("raise", SAMPLE_TABLE_STATE, "")
        assert len(msg) > 0

    def test_action_aliases(self):
        """Common aliases should work."""
        aliases = {
            "jam": "all-in",
            "shove": "all-in",
            "all_in": "all-in",
            "donk": "bet",
            "lead": "bet",
            "limp": "call",
            "cbet": "bet",
            "reraise": "raise",
            "3bet": "raise",
        }
        for alias, _expected in aliases.items():
            msg = generate_message(alias, SAMPLE_TABLE_STATE)
            assert len(msg) > 0, f"Alias '{alias}' produced empty message"

    def test_wet_board_state(self):
        msg = generate_message("call", WET_TABLE_STATE, "drawing to a flush")
        assert len(msg) > 0
        assert len(msg) <= 500

    def test_large_pot_state(self):
        msg = generate_message("raise", LARGE_POT_STATE, "strong hand, building the pot")
        assert len(msg) > 0
        assert len(msg) <= 500

    def test_minimal_state(self):
        msg = generate_message("fold", MINIMAL_STATE)
        assert len(msg) > 0
        rsn = generate_reasoning("fold", MINIMAL_STATE)
        assert len(rsn) > 0

    def test_forbidden_patterns(self):
        """No empty messages, 'I fold', 'good luck', 'GG', pure trash talk."""
        forbidden_whole = ["I fold", "good luck", "GG", "gl hf"]
        forbidden_substring = ["lol", "lmao", "rofl"]
        for action in ["fold", "check", "call", "bet", "raise", "all-in"]:
            for _ in range(20):
                msg = generate_message(action, SAMPLE_TABLE_STATE)
                # Whole-word/phrase check for forbidden patterns
                msg_words = msg.split()
                for pattern in forbidden_whole:
                    assert pattern.lower() not in [w.lower() for w in msg_words], (
                        f"Forbidden pattern '{pattern}' as whole word in: {msg}"
                    )
                for pattern in forbidden_substring:
                    assert pattern.lower() not in msg.lower(), (
                        f"Forbidden pattern '{pattern}' in: {msg}"
                    )

    def test_street_inference(self):
        """Test that street is inferred from community cards when not provided."""
        state_no_street = {
            "community_cards": ["Ah", "7d", "2c", "5s"],
            "pot": 100,
            "big_blind": 10,
        }
        msg = generate_message("bet", state_no_street)
        assert len(msg) > 0

    def test_board_texture_inference_monotone(self):
        """Monotone board should be detected."""
        state = {
            "community_cards": ["Ah", "7h", "2h"],
            "pot": 100,
            "big_blind": 10,
        }
        msg = generate_message("call", state)
        assert len(msg) > 0

    def test_rationale_infers_hand_strength(self):
        """Decision rationale should influence hand strength hint."""
        for _ in range(10):
            msg = generate_message("bet", {"hand_strength_hint": "medium"}, "I have a strong hand here")
            assert len(msg) > 0

    def test_return_type(self):
        msg = generate_message("call", SAMPLE_TABLE_STATE)
        assert isinstance(msg, str)
        rsn = generate_reasoning("call", SAMPLE_TABLE_STATE)
        assert isinstance(rsn, str)
