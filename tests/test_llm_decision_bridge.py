"""Regression tests for LLM prompt player-count framing."""

from src import llm_decision_bridge as bridge


def test_system_prompt_is_not_hard_coded_heads_up():
    prompt = bridge.build_system_prompt()
    assert "heads-up no-limit tournament" not in prompt
    assert "player count" in prompt.lower()


def test_game_prompt_renders_dynamic_player_count():
    prompt = bridge.format_table_state({
        "street": "flop",
        "hole_cards": ["Ah", "Kh"],
        "board": ["5d", "Js", "Qc"],
        "pot": 100,
        "to_call": 0,
        "my_stack": 900,
        "position": "CO",
        "num_players": 6,
        "bb": 10,
        "allowed_actions": ["check", "raise", "all_in"],
    })

    assert "**Players**: 6" in prompt
