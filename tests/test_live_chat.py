"""Tests for live/PVP visible table-talk policy.

Visible live chat should be entertaining and strategically uninformative: the
same decoy pool is used for every action and must not depend on actual hand,
board, or decision rationale.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_live_table_talk_pool_is_common_for_every_action(monkeypatch):
    """Live visible chat must not reveal action/strength/context buckets."""
    from src import chat

    seen_pools = []

    def fake_choice(pool):
        seen_pools.append(tuple(pool))
        return pool[0]

    monkeypatch.setattr(chat.random, "choice", fake_choice)

    state = {
        "board_texture": "monotone",
        "street": "river",
        "pot": 9000,
        "big_blind": 10,
        "hand_strength_hint": "strong",
        "community_cards": ["Ah", "Kh", "Qh", "Jh", "Th"],
    }
    for action in ["fold", "check", "call", "bet", "raise", "all-in"]:
        msg = chat.generate_live_table_talk(action, state, "I have Ah Kh and the nuts")
        assert msg

    assert len(seen_pools) == 6
    assert len(set(seen_pools)) == 1, "all actions must use the same visible chat pool"


def test_live_table_talk_contains_fun_decoys_and_stays_safe():
    from src import chat

    pool = chat.LIVE_TABLE_TALK_MESSAGES

    assert len(pool) >= 50
    assert "folding my pocket aces" in {m.lower() for m in pool}
    assert "i have the nuts" in {m.lower() for m in pool}

    forbidden_placeholders = ("{board_texture}", "{opponent_action}", "{hand_strength_hint}", "{pot_size}", "{street}")
    for msg in pool:
        assert isinstance(msg, str) and msg.strip()
        assert len(msg) <= 500
        assert not any(token in msg for token in forbidden_placeholders)


def test_live_table_talk_sanitizes_actual_card_strings(monkeypatch):
    from src import chat

    monkeypatch.setattr(chat.random, "choice", lambda _pool: "I definitely have Ah Kh")
    msg = chat.generate_live_table_talk("raise", {}, "actual Ah Kh")

    assert "Ah Kh" not in msg
    assert "[redacted]" in msg
