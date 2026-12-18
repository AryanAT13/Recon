"""One palette for the dashboard and the docs, checked for contrast and colour-blind separation.

Two inks carry the project's main rule: amber marks what a model wrote, steel what code computed.
Failure has one hue; passing is the brightest white on the screen, because survivors are rare.
"""

PAGE, SURFACE, HAIRLINE = "#0b0c0e", "#0f1113", "#24282d"
INK, MUTED, FAINT = "#f1efe9", "#8f959b", "#4b5259"
MODEL, CODE, FAIL = "#c98a30", "#3f97bd", "#d64d7d"
MODEL_TEXT, CODE_TEXT = "#ead7b7", "#c9dae2"
MONO = "'Source Code Pro', 'Source Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SERIF = "'Source Serif Pro', 'Source Serif', Georgia, 'Times New Roman', serif"

THEME = {
    "base": "dark",
    "backgroundColor": PAGE,
    "secondaryBackgroundColor": SURFACE,
    "textColor": INK,
    "primaryColor": CODE,
    "borderColor": HAIRLINE,
    "dataframeBorderColor": HAIRLINE,
    "dataframeHeaderBackgroundColor": SURFACE,
    "showWidgetBorder": "true",
    "baseRadius": "none",
    "baseFontSize": "14",
    "font": "monospace",
    "headingFont": "monospace",
    "codeFont": "monospace",
}
