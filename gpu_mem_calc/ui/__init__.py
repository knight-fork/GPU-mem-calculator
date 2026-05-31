from .theme import inject_css
from .components import (
    badge,
    pill,
    card_open,
    card_close,
    section_label,
    metric_block,
    stacked_bar,
    verdict_card,
    fit_matrix_table,
)
from .recommendations import build_recommendations
from .presets import SCENARIO_PRESETS, apply_preset

__all__ = [
    "inject_css",
    "badge",
    "pill",
    "card_open",
    "card_close",
    "section_label",
    "metric_block",
    "stacked_bar",
    "verdict_card",
    "fit_matrix_table",
    "build_recommendations",
    "SCENARIO_PRESETS",
    "apply_preset",
]
