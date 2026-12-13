"""Dashboard palette, validated for contrast and colour-blind separation on the slate surface."""

PAGE, SURFACE, HAIRLINE = "#0e1218", "#141a22", "#232b36"
INK, MUTED, GRID, AXIS = "#e3e8ee", "#8b96a5", "#222a35", "#3a4452"
STRATEGY, BENCHMARK = "#338ced", "#e76624"
POSITIVE, NEGATIVE = "#338ced", "#eb6263"
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEME = {
    "base": "dark",
    "backgroundColor": PAGE,
    "secondaryBackgroundColor": SURFACE,
    "textColor": INK,
    "primaryColor": STRATEGY,
    "borderColor": HAIRLINE,
    "dataframeBorderColor": HAIRLINE,
    "showWidgetBorder": "true",
    "showSidebarBorder": "true",
    "baseRadius": "small",
    "baseFontSize": "14",
    "font": "sans-serif",
    "codeFont": "monospace",
}
