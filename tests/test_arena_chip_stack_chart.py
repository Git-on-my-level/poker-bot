import importlib.util
from pathlib import Path

SCRIPT = Path('/home/ubuntu/.hermes/skills/poker-bot/arena-chip-stack-chart/scripts/arena_chip_stack_chart.py')
spec = importlib.util.spec_from_file_location('arena_chip_stack_chart', SCRIPT)
assert spec is not None
assert spec.loader is not None
chart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chart)


def test_filter_tables_to_competition_season_start_includes_only_season_tables():
    comp = {'startAt': 1782480644116}
    tables = [
        {'id': 'before', 'startedAt': '2026-06-26T00:00:00.000Z', 'tableNumber': 1},
        {'id': 'at_start', 'startedAt': '2026-06-26T13:30:44.116Z', 'tableNumber': 2},
        {'id': 'after', 'startedAt': '2026-06-26T14:00:00.000Z', 'tableNumber': 3},
        {'id': 'unknown_time', 'tableNumber': 4},
    ]

    filtered = chart.filter_tables_to_season(tables, comp)

    assert [t['id'] for t in filtered] == ['at_start', 'after', 'unknown_time']


def test_coverage_label_marks_full_season_vs_recent_page():
    comp = {'startAt': 1782480644116}

    assert chart.coverage_label(comp, recent_only=False) == 'season-start → latest'
    assert chart.coverage_label(comp, recent_only=True) == 'recent page only'
