# Signal Desk — SUMA AI design system

> Direction seed `40fd7a26` · mode: **operate** · the visual world of the SUMA AI web UI.

SUMA AI runs live, outbound AI voice operations, so its console is built as a **broadcast operations desk** — a matte rack of channel strips and ruled registers — not a pastel SaaS dashboard of soft cards. Every surface is restyled around this one idea; the product's data, controls, DOM ids and copy are unchanged.

## Thesis & story

An operator watches the **live board**: each active call is a channel strip with a signal lamp and a running level meter, its status reading like a dispatch board (`DIALING / CONNECTED / DONE`), cost in ₹ forward. The same ruled registers carry campaigns, leads, agents, recordings and settings. States are **printed marks** (hairline idle → solid signal → struck done), never glow-as-decoration.

## Tokens (`:root`)

| Token | Value | Role |
|---|---|---|
| `--console-0` | `#0b0b0d` | deepest ground (page) |
| `--console-1` | `#111113` | rack panel / card |
| `--console-2` | `#161619` | raised well / header strip |
| `--well` | `#0e0e10` | inset input / data well |
| `--rule` | `#26262c` | 1px hairline |
| `--rule-2` | `#34343c` | stronger hairline |
| `--ink` | `#ebeae6` | primary, warm near-white |
| `--ink-2` | `#9b9a93` | secondary (≥4.5:1 on panel) |
| `--ink-3` | `#6d6c66` | tertiary / engraved labels |
| `--signal` | `#ff9e2c` | **the one reserved sodium-amber** — lights only the live/active element |
| `--signal-ink` | `#1a1206` | ink on the signal key |
| `--good` | `#46c06f` | connected / ok call state |
| `--bad` | `#ff5247` | failed / error call state |

The Tailwind config (`app/suma.html`) maps its semantic tokens and the literal colour families (`slate → console greys`, `emerald/green → good`, `rose/red → bad`, `orange/amber/yellow → signal`, `blue/sky/indigo/violet/purple → neutral ink`) onto this palette, so utilities inherit the world. `borderRadius` is `0` on all structural steps (`full` kept for lamps/avatars); `boxShadow` is neutral-only.

## Type

- **Archivo** — UI, display, data. **JetBrains Mono** — labels, codes, call levels, durations, ₹ amounts (uppercase, tracked for labels).
- Fixed rem/px scale (operate mode), not fluid. Mono carries measurement and identity; Archivo carries headings and body.

## Signal discipline

One amber signal, reserved. It lights: the current nav row, the focused input edge (`inset 2px 0 0 signal`), the primary console key (`.btn-primary`), live/dialing lamps and meters, the selected channel strip's left edge. Everything else is ink on console black. `--good`/`--bad` are state colours (call connected / failed), not accents.

## Components

- **Registers, not cards.** Lists and tables are 1px hairline-ruled; `.table` headers are mono-tracked; rows separate on `--rule`.
- **Buttons.** `.btn-primary` = amber console key (dark ink); `.btn-secondary`/`.btn-ghost` = neutral mono keys with hairline borders.
- **Inputs.** Inset `--well` fields; focus fills a 2px signal left-edge, never a glow.
- **Badges** are printed state marks: a square chip + mono tracked label, tinted from `good`/`signal`/`bad`/ink.
- **Icons.** ~96 authored inline line-SVGs (one 1.5–1.6px stroke), replacing the former Material Symbols font. A `paintIcons()` + `MutationObserver` swaps every `.material-symbols-outlined` span (static or JS-rendered) into SVG at render time; size follows `font-size` (em-based holder).
- **Emission** (lamps) is drawn with radial-gradient lenses; **never** a coloured `box-shadow` halo. Elevation shadows are neutral/offset.
- **Browser surfaces** themed: `::selection`, `caret-color`, custom scrollbars, `:focus-visible` outline, `color-scheme: dark`.

## Signature — the on-air rack (Live Calls)

1. A **dispatch readout** strip (Live / Dialing / Auto-Call / Remaining) in hairline plates.
2. A **register of channel strips**: `CH01…` channel number, signal lamp (green connected / amber dialing), name, a live **VU level meter**, mono phone, dispatch badge, agent · duration · ₹cost. Selected strip takes the amber left edge.
3. An **`ON AIR · MASTER`** strip over the live transcript, with a master VU meter and the dispatch status; the AI/caller turns render in warm-container / well bubbles (Telugu/Hinglish code-mix intact).

The **dialer** is re-skinned as a hand console (matte black slab, hairline notch, console dial keys with mono sublabels, green go / red end, a level meter in-call).

## Surfaces

- `app/suma.html` — the single-page operator console (dashboard, live calls, dialer, campaigns, leads, agents/employees, call history, appointments, team, settings). Direction contract is the first child of `<body>`.
- `app/login.html` — the reference implementation of the world (the rack-unit sign-in panel).
- Legacy standalone pages (`single`, `campaign`, `ai_agent`, `history`, `dashboard`, `voice_tuning`) — remapped into the same tokens, fonts, hairlines and signal, with their existing inline-SVG icons re-inking on the dark ground.

## Accessibility

Ink tiers hold ≥4.5:1 on their panels; `:focus-visible` is a 2px signal outline; the amber signal plus square printed marks keep call states distinguishable beyond hue; `prefers-reduced-motion` disables lamp/meter animation.

## Constraints honoured

Visual-only: every screen, control, DOM id, form field, JS function, fetch/API call and copy string is preserved; the SUMA AI name and English UI labels stay; no customer PII is exposed or fabricated. Detector (`detect.mjs`, degraded/regex) is clean on `suma.html` and all six legacy pages.

> Finish review: the shipped `impeccable-finish-reviewer` / `impeccable-documenter` subagents were not run in this pass (session usage limit). This file is authored from the built world; a finish review remains a recommended follow-up.
