---
version: alpha
name: Neutral
description: Dense, calm interface for services, tables, calendars and admin panels. English, Russian and Hebrew, light and dark.
colors:
  primary: "#16181d"
  light:
    primary: "#16181d"
    primary-hover: "#30343c"
    on-primary: "#ffffff"
    surface: "#ffffff"
    surface-raised: "#ffffff"
    surface-muted: "#f5f6f7"
    text: "#16181d"
    text-soft: "#3d434d"
    text-muted: "#5f6672"
    line: "#e1e4e8"
    line-control: "#868d98"
    accent: "#1f5fd6"
    accent-soft: "#e9f0fd"
    success: "#137a48"
    success-soft: "#e5f5ec"
    warning: "#8a5208"
    warning-soft: "#fdf1dc"
    danger: "#b3261e"
    danger-soft: "#fdebe9"
  dark:
    primary: "#eef0f3"
    primary-hover: "#cfd4db"
    on-primary: "#121417"
    surface: "#121417"
    surface-raised: "#1b1e23"
    surface-muted: "#23272e"
    text: "#eef0f3"
    text-soft: "#c5cad2"
    text-muted: "#98a0ac"
    line: "#2c3138"
    line-control: "#78818e"
    accent: "#86b0ff"
    accent-soft: "#1c2c4b"
    success: "#6fd3a0"
    success-soft: "#143325"
    warning: "#f0b75f"
    warning-soft: "#3a2a10"
    danger: "#ff9b92"
    danger-soft: "#431c19"
typography:
  h1:
    fontFamily: IBM Plex Sans
    fontSize: 26px
    fontWeight: 600
    lineHeight: 1.25
  h2:
    fontFamily: IBM Plex Sans
    fontSize: 20px
    fontWeight: 600
    lineHeight: 1.3
  h3:
    fontFamily: IBM Plex Sans
    fontSize: 17px
    fontWeight: 600
    lineHeight: 1.35
  figure:
    fontFamily: IBM Plex Sans
    fontSize: 25px
    fontWeight: 600
    lineHeight: 1.25
  body:
    fontFamily: IBM Plex Sans
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.5
  reading:
    fontFamily: IBM Plex Sans
    fontSize: 17px
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: IBM Plex Sans
    fontSize: 14px
    fontWeight: 500
    lineHeight: 1.4
  code:
    fontFamily: IBM Plex Mono
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.5
spacing:
  "1": 4px
  "2": 8px
  "3": 12px
  "4": 16px
  "5": 24px
  "6": 32px
  "7": 48px
  "8": 72px
rounded:
  sm: 6px
  md: 8px
  lg: 10px
motion:
  fast:
    duration: 120ms
    timingFunction: ease-out
  panel:
    duration: 200ms
    timingFunction: ease-out
components:
  button-primary:
    backgroundColor: "{colors.light.primary}"
    textColor: "{colors.light.on-primary}"
    rounded: "{rounded.md}"
    height: 38px
  button-secondary:
    backgroundColor: "{colors.light.surface}"
    textColor: "{colors.light.text}"
    rounded: "{rounded.md}"
    height: 38px
  input:
    backgroundColor: "{colors.light.surface}"
    textColor: "{colors.light.text}"
    rounded: "{rounded.md}"
    height: 38px
  card:
    backgroundColor: "{colors.light.surface-raised}"
    textColor: "{colors.light.text}"
    rounded: "{rounded.lg}"
    padding: 16px
  badge-success:
    backgroundColor: "{colors.light.success-soft}"
    textColor: "{colors.light.success}"
    rounded: "{rounded.sm}"
  badge-warning:
    backgroundColor: "{colors.light.warning-soft}"
    textColor: "{colors.light.warning}"
    rounded: "{rounded.sm}"
  badge-danger:
    backgroundColor: "{colors.light.danger-soft}"
    textColor: "{colors.light.danger}"
    rounded: "{rounded.sm}"
---

# Design system: Neutral

The one entry point for the look of a project. The values above are binding, the text says how to use them. The same
values as CSS are in `tokens.css`, the components in `components.css`, a whole page in `example.html`.

## Overview

A working tool, not a poster. The page shows data and lets the user act on it; the interface itself stays in the
background.

- **Dense, not cramped.** Text of 15px, table rows of 56px, thin lines instead of empty space between groups.
- **Almost without colour.** Ink on white. Blue means "selected", "link" or "focus". Green, amber and red mean a
  state. Colour never decorates.
- **Flat.** Lines and surfaces separate things. Only what floats above the page has a shadow.
- **The same in three languages and two themes.** English, Russian and Hebrew; light and dark; phone and desktop.

It fits services, dashboards, calendars, lists and forms. A portfolio, a long article or a playful product for a wide
audience needs a style of its own; take only the rules on accessibility, languages and states from here.

## Colors

Use a colour by its role, never by its value. The CSS name is the role with a prefix: `--color-surface`.

| Role | Use |
|---|---|
| `primary`, `primary-hover`, `on-primary` | The main button and the text on it. |
| `surface` | Background of the page. |
| `surface-raised` | Cards and dialogs. In the dark theme it is lighter than the page. |
| `surface-muted` | Side menu, head of a table, disabled controls. |
| `text`, `text-soft`, `text-muted` | Main text; longer secondary text; captions, times, placeholders. |
| `line` | Lines between things and frames of cards. Decoration only. |
| `line-control` | Frame of a field or a button. Darker, because the frame shows where to click. |
| `accent`, `accent-soft` | Link, focus ring, current menu item, selected row. |
| `success`, `warning`, `danger`, each with `-soft` | A state: text in the strong colour on its soft background. |

Rules:
- Text has a contrast of at least 4.5:1 with its background, a control frame and a focus ring at least 3:1, in both
  themes. The pairs above meet this. Check every new pair.
- A state is never told by colour alone: the badge says "2 places left", it is not only amber.
- **Changing the accent for a project** is the usual way to give it a face: change `accent` and `accent-soft` in both
  themes, check the contrast, leave the rest.
- Charts take their colours from a palette of their own. State colours are not for the series of a chart.

Themes (`light-dark()` in CSS, browsers from 2024 on): the page follows the system. A switch sets `data-theme="light"` or `data-theme="dark"` on the `html` element.
The dark theme is not an inversion; its values are chosen.

## Typography

**IBM Plex Sans** for everything, **IBM Plex Sans Hebrew** for Hebrew, **IBM Plex Mono** only for code and
identifiers. The two sans families are drawn together, so a line with two scripts looks even.

| Level | Size / line / weight | Use |
|---|---|---|
| `h1` | 26 / 1.25 / 600 | Name of the page, once. |
| `h2` | 20 / 1.3 / 600 | A section. |
| `h3` | 17 / 1.35 / 600 | Name of a card, a dialog or a block. |
| `figure` | 25 / 1.25 / 600 | A key number. |
| `body` | 15 / 1.5 / 400 | Interface and tables. |
| `reading` | 17 / 1.6 / 400 | Text of more than two paragraphs, lines of at most 70 characters. |
| `label` | 14 / 1.4 / 500 | Labels, heads of columns, badges. Nothing is smaller than 14px. |
| `code` | 14 / 1.5 / 400 | Code. |

In CSS a level is one value: `font: var(--text-h2)`. Text in fields is 16px on a touch screen (`--text-field`),
because phones zoom into smaller ones.

Rules:
- Weights are 400, 500 and 600 only. No italics: Hebrew has none.
- No capitals for whole words and no letter spacing: Hebrew has no capitals, and spacing spoils it.
- Numbers in columns use figures of equal width (class `num`).
- Load only the weights and scripts in use, from the project's own server (for example the `@fontsource` packages),
  not from a foreign font service.

## Layout

- Spacing is taken from the scale only: 4, 8, 12, 16, 24, 32, 48, 72 (and 2px inside a badge or a view switch). Inside a group 8 to 12, between groups 24,
  between large sections of a public page 48 to 72.
- Desktop: a side menu of 216px and the content, at most 1200px wide. With fewer than four places to go, a row of
  links on top is enough.
- Below 760px there is one column with edges of 16px, the menu becomes a row that scrolls, and a table becomes a list
  of cards. The page itself never scrolls sideways; a wide table scrolls inside its own frame.
- Order on a page: name and main action, key numbers if there are any, search and filters, data, details.
- Check 390, 768 and 1440 pixels.

Fixed sizes:

| Token | Value | Use |
|---|---|---|
| `--control-height` | 38px | Buttons, fields, items of a menu; 44px on a touch screen. |
| `--control-height-sm` | 32px | Small button, parts of a view switch; 44px on a touch screen. |
| `--row-height` | 56px | Least height of a table row. |
| `--side-width` | 216px | Side menu. |
| `--page-width` | 1200px | Widest content. |

Three languages:
- The `html` element carries `lang` and `dir` (`rtl` for Hebrew).
- Only logical properties: `margin-inline-start`, `padding-inline`, `border-inline-end`, `text-align: start`. Never
  `left` and `right`.
- Arrows and "next" icons turn over in Hebrew (class `icon-directional`); clocks, ticks, logos and media controls do
  not.
- Times, phone numbers, addresses of pages and Latin names inside Hebrew text go into a `bdi` element.
- Dates, numbers and money come from `Intl`, plurals from `Intl.PluralRules`: Russian has three forms.
- Russian text is about a third longer than English. A button grows with its text; nothing has a fixed width.

## Elevation & Depth

Three levels: the page, a surface with a line around it, and an overlay (menu, dialog, message) with
`--shadow-overlay`; behind a dialog the page is darkened with `--color-scrim`. Cards have no shadow and are never put inside cards.

## Shapes

Radius 6 for small things (badge, item of a menu), 8 for buttons and fields, 10 for cards, tables and dialogs. Pills
and circles only for avatars. A line is always 1px.

Icons are drawn as lines, 20px, 1.75px thick, in the colour of the text, from one set (Lucide). An icon without a text
needs an accessible name. No emoji as icons.

## Motion

Motion explains a change and is otherwise absent. 120ms for a hover, 200ms for a panel or a dialog. Nothing moves when
the page loads, nothing moves by itself. With `prefers-reduced-motion` nothing moves at all.

## Voice & Content Strategy

- Short and plain. A button names the action with a verb: "Add a class", not "OK" or "Submit".
- An error says what happened and what to do: "This time is taken. Choose another." No codes, no blame.
- An empty list says what will be here and offers the first step.
- Each language is written, not translated word by word. Russian and Hebrew interfaces use the same tone as English.
- Real content in every design: long names, no picture, zero, a thousand.

## Components

Take the class from `components.css` before writing a new one. Each control has the states: normal, hover, focus,
disabled, and where it fits loading and error.

| Component | Class | Rules |
|---|---|---|
| Button | `btn`, `btn-primary`, `btn-danger`, `btn-text`, `btn-sm` | One primary button in the head of a page, in a form or in a dialog. The danger button is for what cannot be undone, and asks first. While it works it is disabled and says so ("Saving"). |
| Field | `field`, `input` | The label is always above; a placeholder is no label. The error stands below, tied with `aria-describedby`, and the field has `aria-invalid`. |
| View switch | `segmented` | Two to four views. The current one has `aria-pressed="true"`. |
| Badge | `badge`, `badge-info`, `badge-success`, `badge-warning`, `badge-danger` | One or two words of state. It is not a button. |
| Card | `card` | One thing with its actions. For a list of equal things a table is better on a wide screen. |
| Key numbers | `stats` | Up to four, in one frame. Only numbers that lead to a decision. |
| Table | `table-wrap`, `table` | Numbers at the end side, the name of the row in weight 500. Sorting is shown by an arrow and `aria-sort`. |
| Month | `month`, `month-head`, `month-day`, `month-event`, `month-more` | See Calendar below. Wide screens only. |
| Message | `alert`, `alert-warning`, `alert-danger` | Stays in the page near its cause. |
| Dialog | `dialog` | The `dialog` element. Short question, the action at the end. Escape closes it. |
| Empty list | `empty` | One sentence and one button. |
| Loading | `skeleton` | After 300ms, in the shape of what comes. |
| Frame of a page | `app`, `side`, `main`, `topbar`, `toolbar` | See Layout. |

Calendar:
- Phone: a list by day. Week and month are views for a wide screen.
- An event shows time, name and state. At most three events in a cell of a month, then "2 more".
- The week starts on Sunday for Hebrew, on Monday for Russian, by the locale for English.
- Today has the number in `accent` (`aria-current="date"`), a past day has `text-muted` (class `past`), a full or
  cancelled event has the class `closed`.

Every control works with the keyboard, in the order of the page, with a visible focus. On a touch screen each target
is at least 44px high.

## Do's and Don'ts

- Do start from the content and the main action of the page, then place the parts.
- Do keep one main action in each place, and lines instead of boxes inside boxes.
- Do look at the page in Hebrew and in the dark theme before calling it done.
- Don't write a colour, size or radius that is not a token. If one is missing, add a token here first.
- Don't use gradients, glass, glow, or a coloured stripe at the side of a card.
- Don't add a heading above a heading, numbers of sections, or decoration without meaning.
- Don't hide what matters behind hover: a phone has none.

Before it is done:
1. 390, 768 and 1440 pixels; nothing scrolls sideways.
2. Light and dark; English, Russian and Hebrew.
3. Keyboard only; focus is visible.
4. Empty, loading, error, very long text.
5. Contrast of each new pair of colours.

<!-- ui-kit: the part of this project -->

## This project

Everything above comes from a shared kit and is not edited here, as are `web/tokens.css` and `web/components.css`.
`ui-kit.json` records their version and checksums.

One page, `web/index.html`. `web/tokens.css`, `web/components.css` and `web/style.css` are inlined into it.

- `--page-width` is 800px here and not 1200px, set in `web/style.css`: the page is a form and one list.
- The fonts are not bundled, the page shows the system font: it is one self-contained document without file routes.
- Languages: English and Russian.

Components of this page (`web/style.css`):

| Component | Class | Rules |
|---|---|---|
| Queue indicator | `live` | Ring: idle. Filled dot and a counter: working. Square and a text: no answer or refused. |
| Progress bar | `bar` | Under a badge that says the state and the percentage. |
| Paging | `pager` | Small buttons; the current page has `aria-current="page"`, a heavier weight and an accent frame. |
| Job list | `jobs` | A table; below 760px each job is a block: name, state, actions. |
