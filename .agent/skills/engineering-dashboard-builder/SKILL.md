---
name: engineering-dashboard-builder
description: Design and build high-craft engineering, telemetry, ML, and observability dashboards. Use when the user asks to create, design, or code a dashboard, monitoring interface, telemetry viewer, or control panel, or wants curated UI template proposals inspired by Mobbin and Dribbble before generating clean, production-grade dashboard code.
---

# Engineering Dashboard Builder

Research real UI design references on Mobbin and Dribbble, propose 4 curated templates, and build high-craft, distraction-free engineering dashboards grounded in real product benchmarks (Linear, Vercel, Grafana, Datadog, IBM Carbon) while strictly avoiding feature bloat.

## When to Use

- The user wants to build a dashboard for telemetry, Edge AI inference, computer vision streams, ML metrics, hardware monitoring, or system observability.
- The user asks for clean, designer-grade UI inspiration or templates from Mobbin/Dribbble before coding an interface.
- The user wants a focused, functional tool rather than a bloated boilerplate app.

## Workflow

### Step 1: Search Real Design References (Mobbin & Dribbble)

Before proposing templates, use web search (when available) to look up concrete, high-craft UI patterns matching the user's domain on **Mobbin** and **Dribbble** (for example: `site:mobbin.com dashboard telemetry`, `site:dribbble.com engineering observability dashboard`, `site:dribbble.com dark mode analytics interface`).

- Extract actionable layout patterns, component hierarchies, visual treatments, and structural ideas from real designer shots and production screens.
- Filter out Dribbble eye-candy that sacrifices usability (unreadable micro-text, fake 3D blobs, floating glass cards with no data density) and retain only patterns that work in a real engineering tool.

### Step 2: Propose 4 Curated Templates

Identify the core metrics or streams the user needs to display (inferring from context when obvious) and present **4 distinct, high-craft template directions** grounded in the Mobbin/Dribbble references found.

For each of the 4 proposals, briefly specify:

1. **Name and Inspiration Source** (e.g., *Mobbin Linear-style Minimalist Telemetry*, *Dribbble High-Contrast Tactical HUD*, *Grafana High-Density Ops*, *Vercel Clean Light/Dark Split* - citing the layout traits drawn from the references).
2. **Layout Architecture** (e.g., 70/30 live viewport + KPI rail, asymmetric bento grid, single-screen fixed HUD without scroll).
3. **Color and Surface Palette** (exact hex hierarchy and accent discipline).
4. **Best Fit** (why it suits their specific use case).

Keep the 4 proposals concise and scannable, then ask the user which template they want to generate (or if they want to combine elements). Do not write the full application code until they confirm a template, unless they explicitly asked to skip selection and build immediately.

### Step 3: Code the Dashboard in the Chosen Spirit

Once the user selects a template, generate clean, production-ready code that strictly embodies the chosen aesthetic and respects every design rule below.

#### 1. Strict Scope Discipline (Zero Feature Bloat)

- Build **only** the panels, metrics, streams, and controls requested by the user or strictly required to operate their system.
- Do not add unrequested sidebars, fake user profiles, notification bells, multi-page navigation, marketing headers, or placeholder KPI cards.
- Every pixel on screen must earn its place by displaying real signal or actionable controls.

#### 2. Visual Craft and Anti-"AI Slop" Rules

- **Typography:** Pair a clean geometric sans-serif (`Inter`, `Geist Sans`, or `IBM Plex Sans`) for labels with a monospace font (`JetBrains Mono` or `Geist Mono`) for values, logs, and coordinates. Always apply `font-variant-numeric: tabular-nums` to dynamic numbers so live counters (FPS, latency, memory) never jitter horizontally.
- **Surface and Border Hierarchy:**
  - *Dark mode:* Never use pure `#000000`. Layer close charcoal surfaces (`#09090B` base canvas, `#111114` panel surface, `#18181B` elevated/hover state) separated by crisp `1px` subtle borders (`rgba(255, 255, 255, 0.08)`).
  - *Light mode:* Use `#FAFAFA` base canvas, `#FFFFFF` panels, and `1px` `#E4E4E7` borders.
  - Avoid heavy drop shadows, glowing neon borders, gradients, and decorative glassmorphism.
- **Strict Semantic Color Discipline:** Keep all UI chrome strictly monochrome (grays, off-white, muted slate). Reserve color exclusively for data series and system states: emerald green (`#10B981`) for nominal/connected, amber (`#F59E0B`) for warning/high latency, and crimson (`#EF4444`) for error/disconnected.
- **Data Density and Alignment:** Align labels, baselines, and grid gutters rigorously. Use compact status pills, clean sparklines or lightweight canvas/SVG charts, and concise unit labels (`ms`, `FPS`, `MB`).

#### 3. Architecture and Stack

- Choose the lightest stack that fits the target environment (for example, a self-contained HTML/Tailwind/Vanilla JS interface for embedded Edge/Python FastAPI servers, or clean React + Tailwind + lightweight charting for desktop web apps).
- Wire clean, well-structured data hooks or WebSocket/HTTP endpoints so connecting real backend telemetry requires minimal effort.

## Gotchas

- **Dribbble trap:** Many Dribbble shots prioritize aesthetics over function (excessive padding, low contrast, decorative charts). Always translate Dribbble visual polish into usable, readable engineering layouts.
- **Over-engineering:** Resist the urge to "enrich" a simple 3-metric telemetry view with extra charts, theme switchers, or settings modals the user never asked for.
- **Generic AI styling:** Avoid purple-blue gradients, rounded pill cards with huge padding, emoji icons in headers, and low-contrast gray-on-gray text. Keep contrast sharp and clinical.