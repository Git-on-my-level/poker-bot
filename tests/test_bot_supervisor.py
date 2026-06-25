"""Tests for scripts/bot_supervisor.py watchdog process detection."""

from types import SimpleNamespace

from scripts import bot_supervisor


COMP_ID = "cmqma3c2d3sgjnq1qduj0mgv7"


def test_find_bot_process_ignores_bash_nohup_wrapper(monkeypatch):
    """The supervisor must track the python bot PID, not its launch shell.

    `ps aux` shows the detached bash wrapper before the real python process on
    this host. The old substring matcher saw "python" inside the bash command
    line and could persist the wrapper PID, then miss a dead bot later.
    """
    ps_output = f"""
416718 bash bash -c cd /workspace/poker-bot && source .venv/bin/activate && nohup /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml > /workspace/poker-bot/data/logs/bot.log 2>&1 < /dev/null &
416719 python3 /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml
"""

    monkeypatch.setattr(
        bot_supervisor.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=ps_output),
    )

    assert bot_supervisor.find_bot_process(COMP_ID) == 416719


def test_find_bot_process_returns_none_for_only_bash_wrapper(monkeypatch):
    ps_output = f"""
416718 bash bash -c cd /workspace/poker-bot && source .venv/bin/activate && nohup /workspace/poker-bot/.venv/bin/python3 -u -m src.main --competition playground --competition-id {COMP_ID} --strategy-profile /workspace/poker-bot/strategy_profile_pvp.yaml > /workspace/poker-bot/data/logs/bot.log 2>&1 < /dev/null &
"""

    monkeypatch.setattr(
        bot_supervisor.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=ps_output),
    )

    assert bot_supervisor.find_bot_process(COMP_ID) is None


def test_material_loss_threshold_scales_with_stack():
    assert bot_supervisor._material_loss_threshold(1_000) == 50
    assert bot_supervisor._material_loss_threshold(16_146) == 807.3000000000001
