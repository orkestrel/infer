---
version: alpha
name: Orkestrel execution study
description: A local measurement instrument that makes a small model's execution decisions inspectable.
colors:
  background: '#eef2f6'
  surface: '#ffffff'
  subtle: '#f6f8fb'
  ink: '#172a3e'
  muted: '#607082'
  border: '#d5dfe8'
  control-border: '#8392a3'
  primary: '#2851bc'
  primary-hover: '#1f3f95'
  worker: '#087f78'
  baseline: '#75849b'
  error: '#ad3242'
  focus: '#345dd1'
  scrollbar: '#a0afbd'
  scrollbar-hover: '#74869a'
  scrollbar-active: '#52677c'
  scrollbar-track: '#e7edf3'
typography:
  sans:
    fontFamily: "'Aptos', 'Segoe UI', system-ui, sans-serif"
  display:
    fontFamily: "'Arial Narrow', 'Aptos Display', 'Segoe UI', sans-serif"
  mono:
    fontFamily: "'SFMono-Regular', Consolas, 'Liberation Mono', monospace"
rounded:
  panel: 0.75rem
  control: 0.45rem
spacing:
  panel: 1.5rem
  page-max: 78rem
  chart-height: 18.75rem
components:
  button:
    backgroundColor: '{colors.surface}'
    color: '{colors.ink}'
  button-primary:
    backgroundColor: '{colors.primary}'
    color: '{colors.surface}'
  panel:
    backgroundColor: '{colors.surface}'
    color: '{colors.ink}'
  field:
    backgroundColor: '{colors.surface}'
    color: '{colors.ink}'
---

> The browser application this design describes was removed at the user's word (`plan.md` O23). This stays as the record of what was built.

## Research revision

The comparison now shows regret including decision overhead for fixed routes, threshold, formula, linear and dense models. Route regret and overhead remain separately readable. Existing timing and training charts remain. No risk/coverage or confidence chart is added before calibration exists. The model explanation describes its five features and eight-unit hidden layer. Full revised application rendering remains a pending gate in [reports/revision.md](reports/revision.md).


# Orkestrel execution study design

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state.

## Overview

The visual reference is a bench instrument: two execution paths, a repeatable recipe, and the
evidence needed to judge the result. The page opens empty. Its charts acquire points only when
the study reports a completed observation or training step.

The audience is a developer evaluating a portable TypeScript model inside the Orkestrel
ecosystem. The request calls for a runnable visual study and a project that can be continued.
It establishes an English developer tool; it establishes no country-specific commercial flow.
The interface uses English labels and `en-US` numeric formatting. There is no locale switch,
authentication, remote service, saved workspace, or publishing workflow.

The primary setting is a desktop browser during development. The same controls remain available
on a narrow screen with natural document scrolling. The visual signature is the cobalt and
teal comparison of the calling thread and worker pool, carried through measured points and
predicted cost bars. Quiet native controls take precedence over decorative motion.

The application has one screen and no inherited screen design. Its canonical source is the
shipped `app/browser/index.html`, interpreted by `CostApplication`. Runtime tokens in
`src/styles/_tokens.scss` own the values. This document mirrors those tokens; it does not
generate a second theme. No framework adapter sits between tokens and Sass consumers.

## Colors

White panels sit on a cool gray page. Ink carries primary text; muted text carries units,
method notes, and secondary labels. Decorative panel borders use `border`; field and outlined
button boundaries use the darker `control-border`. Cobalt marks the primary action, the calling
thread, and the dense model. Teal marks worker execution. Gray marks fixed or linear baselines.

The chart legend pairs hue with names. Measured inline points are circles and worker points are
squares. The linear loss line is dashed. Error text names the failed action or required field
correction and accompanies `aria-invalid`; color alone never carries the refusal.

The shipped theme is light. Forced-colors rules use native system colors for chart strokes and
button boundaries. A future theme changes semantic tokens through the token owner rather than
copying component rules.

## Typography

All font stacks are local. The interface requests no font assets or font service. The sans stack
serves copy, controls, and tables. The display stack tightens the title and section headings.
The monospace stack carries elapsed times, progress counts, loss, and chart ticks. Numeric
content uses tabular figures where the host font supports them.

Headings use sentence case. Compact uppercase eyebrows distinguish evidence sections and remain
secondary to their headings. Body line height is 1.5; explanatory copy uses up to 1.7. Font
fallbacks may vary by operating system without changing the page's information order.

## Layout

The document owns vertical scrolling. The content width is capped at `78rem`, with `1.5rem`
desktop side padding. A compact header precedes the study title, controls, execution totals,
charts, policy comparison, inspector, and observations.

At widths below `960px`, the profile moves below the introduction and the inspector stacks
above the observations. Below `680px`, execution totals and charts become single columns.
The page never locks the body to a viewport height.

The observation table owns its bounded overflow region and shows nine rows per page. Its
selection is transient session state because the evidence exists only in memory. It is not
written to the URL. Starting another study creates another evidence session and returns to
the first observation page.

Chart drawing frames reserve `18.75rem` before execution and retain that height through
measurement and fitting. The SVG fills the reserved frame, so its responsive coordinate system
does not move adjacent content. Native progress uses actual completed work within the named
phase: workloads during measurement, epochs during fitting. It does not estimate elapsed
completion time. The button labels remain unchanged while disabled.

## Elevation and depth

Borders and surface tones separate groups. The interface uses no decorative shadow, blur,
glass panel, or floating promotion. Only the observation header is sticky, inside its table's
scroll region. No overlay blocks the evidence while a study executes.

## Shapes

Panel corners use `0.75rem`; controls use `0.45rem`. Dividers are one pixel. The brand mark and
empty chart mark are simple circles, while worker data points are squares. These shapes are
made with native markup and SVG; they require no downloaded illustration.

## Components

### Canonical UI map

| Capability                          | Owner                                       | Decision                                                                                  |
| ----------------------------------- | ------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Workload, split, and fitting recipe | `app/core/constants.ts` and `CostStudy`     | Browser controls do not invent separate settings.                                         |
| Evidence lifecycle                  | `CostSession`                               | One session owns its abort signal and retained observations.                              |
| DOM interactions and feedback       | `CostApplication`                           | One application binds one session; stale session callbacks cannot repaint it.             |
| Measured charts                     | `CostChart`                                 | Native SVG draws only supplied observations, with a numeric table alternative.            |
| Fields and selection                | Native input, datalist, and select          | Operating-system popup styling and keyboard behavior are accepted.                        |
| Input validation                    | `parseCostInspection`                       | Subjects and factors must belong to the measured recipe.                                  |
| Status                              | `#status`                                   | One persistent polite live region names progress, completion, abort, failure, and export. |
| Result export                       | `CostApplication.download`                  | Native JSON download, clearly marked incomplete when the study stopped early.             |
| Pagination                          | `CostSession.page` and observation controls | Nine-row pages, clamped to recorded rows.                                                 |
| Tokens                              | `src/styles/_tokens.scss`                   | Canonical values consumed by the generated Sass sheet.                                    |

There is no recurring multi-screen workflow requiring a separate UX contract. New flows first
reuse these owners or define a domain boundary that explains the difference.

### Token mapping

| Document token                           | Runtime token                                             | Consumers                                                   |
| ---------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------- |
| `colors.background`, `surface`, `subtle` | `--learn-background`, `--learn-surface`, `--learn-subtle` | Document, panels, disabled fields, table header, bar tracks |
| `colors.ink`, `muted`                    | `--learn-ink`, `--learn-muted`                            | Copy, controls, units, chart text                           |
| `colors.border`, `control-border`        | `--learn-border`, `--learn-control-border`                | Panel separators, fields, outlined buttons                  |
| `colors.primary`, `primary-hover`        | `--learn-primary`, `--learn-primary-hover`                | Primary action, links, inline series, dense series          |
| `colors.worker`, `baseline`              | `--learn-worker`, `--learn-baseline`                      | Worker and baseline series                                  |
| `colors.error`, `focus`                  | `--learn-error`, `--learn-focus`                          | Field refusal, failed status, visible focus                 |
| `colors.scrollbar*`                      | Corresponding `--learn-scrollbar*`                        | Global standards-based and WebKit scrollbar rules           |
| `typography.sans`                        | `--learn-font`                                            | Document and native controls                                |
| `typography.display`                     | `--learn-display`                                         | Page and section headings                                   |
| `typography.mono`                        | `--learn-mono`                                            | Measurements, loss, progress, chart text                    |
| `rounded.panel`, `control`               | `--learn-radius`, `--learn-control`                       | Panels and controls                                         |
| `spacing.panel`, `page-max`              | `--learn-space`, `--learn-width`                          | Panel padding and document width                            |
| `spacing.chart-height`                   | `--learn-chart-height`                                    | Empty and populated chart frames                            |

Token edits happen in `_tokens.scss`, followed by this mirror. Runtime verification reads the
compiled stylesheet and the displayed browser, rather than treating this table as evidence
that CSS resolved correctly.

### Foundational visual states

Enabled controls show a pointer cursor, border or color hover feedback, a three-pixel focus
outline, and a one-pixel pressed offset. Disabled controls retain their label and geometry,
reduce opacity, and use the default cursor. Reduced motion removes the pressed offset.

There is no progress animation or skeleton. A native determinate progress bar advances from
actual callbacks. An aborted or failed session retains every complete recorded row and offers
an export when rows exist. A fresh study replaces that session's evidence. Completed results
unlock prediction; partial training never masquerades as a completed result.

A persisted `pagehide` aborts active work while preserving the application listeners. Returning
through the browser's back/forward cache leaves the controls usable for another study. A
non-persisted `pagehide` tears the application down permanently.

### Buttons and actions

`Start study` is the only solid primary action. `Abort` is an outlined action during execution.
It propagates cancellation and preserves completed measurements; it requires no confirmation.
`Export result` is a quiet action after the study stops. Its downloaded filename distinguishes
a complete result from partial evidence. Export does not send results to a service.

The inspector's `Predict cost` button commits the selected inputs. Editing an input clears the
previous prediction, so an estimate cannot remain attached to different inputs. Invalid input
preserves the entered value, explains the allowed values, and returns focus to Subjects.

### Navigation and data display

The page has no internal routing. A skip link reaches the study. Previous and next controls
have explicit accessible names and become unavailable at the table's boundaries.

Measured points use subjects × factors on the horizontal axis and elapsed milliseconds on
the vertical axis. Every point represents a median over complete executions. Raw paired
durations remain in the exported JSON. Training curves show the trainer's normalized
half-squared loss over log cost targets, with epoch zero retained.

The policy comparison is labeled `Held-out paired measurements`. Its bars combine selected
measured medians with measured feature and prediction overhead. The explanatory text names
paired replay and states its limit. A model losing to a fixed policy is a valid visible outcome.
The inspector separates predictions from recorded timings and identifies train or held-out
membership for the selected row.

### Forms, feedback, and iconography

Both forms use `novalidate` and application-owned messages. The factors and model selects are
native. Their open popups remain browser owned. The numeric subjects input advertises the
measured values with a datalist and validates the committed request.

The interface has no dialogs, search, uploads, credentials, date controls, or destructive
persistence. Export uses the browser's download mechanism. Decorative arrow glyphs are hidden
from assistive technology when an adjacent text label names the action.

### Motion and scrollbars

Charts update directly to their recorded values without tweening. No simulated progress,
animated particles, or automatic data generation is present. Global scrollbar tokens cover
thumb, track, hover, and active states; forced-colors mode yields to the browser.

## Maintenance rules

- Preserve the distinction between measurement, prediction, and paired replay in labels and exports.
- Keep a stopped study's completed evidence inspectable until the next study starts.
- Keep units, input boundaries, and the complete result comparison visible beside their claims.
- Update this document when a shared token, control behavior, or evidence representation changes.
- Do not preload plausible benchmark numbers, hide a losing baseline, or animate a synthetic loss curve.
- Do not add a control until its value changes the actual study or prediction contract.
