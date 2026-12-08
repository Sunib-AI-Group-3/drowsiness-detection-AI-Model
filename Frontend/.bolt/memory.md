# Project memory

## Product intent & audience

- **VigilAI** — real-time dual-model drowsiness detection dashboard (web app, not marketing site).
- Targets drivers/safety monitoring use case; audience expects mission-control style live telemetry.
- Currently frontend-only with a built-in simulation engine; designed to later accept a real Python backend video stream (MJPEG `<img>` or `<video>`).
- Alert history persists to a Supabase database (episodes survive reloads).

## Brand personality & voice

- Technical, vigilant, safety-critical — like an avionics/telemetry HUD.
- Voice: terse status labels (AWAKE, SUSPECTED MICROSLEEP), monospace numerics, no marketing copy in-UI.

## Visual design & UX direction

- **Dark Glassmorphism** aesthetic; background `#060913`.
- 2–3 large soft ambient radial glow orbs behind cards; orb color dynamically reflects drowsiness status: Emerald `#10B981` (awake), Amber `#F59E0B` (low), Orange `#F97316` (high), Crimson `#EF4444` + pulse (microsleep), Slate/Cyan (looking away).
- Glass cards: `bg-white/[0.04] backdrop-blur-xl border border-white/10 rounded-2xl` with inset top highlight shadow.
- Typography: Inter/Plus Jakarta Sans for UI; `font-mono tabular-nums` for all timers/FPS/percentages to prevent layout jitter.
- Layout: top glass navbar (title, connection pill `Connected • 16.0 FPS`, lighting badge, face counter, camera + mute toggles); main grid 65/35 — left camera panel with simulated AR overlay (bounding box, eye state tags, floating mini-HUD, scan-line effect), right telemetry stack; bottom alerts log + floating simulation dock.
- Telemetry stack: status banner with neon border glow, circular combined gauge (60% Eye + 40% Face fusion), dual-model mini cards (Eye CNN with OO/DD/CC/OC pattern pill; Face Mesh), closure timers (bilateral 2.5s threshold, unilateral, droopy), abnormal-episodes counter (30s window), failsafe/recovery pill with progress bar.
- Simulation dock with 5 scenario buttons driving all color states.

## Decisions, constraints & rationale

- Stack: Vite + React, Tailwind, lucide-react only (per global instructions); `@/` path alias for imports.
- Simulation engine lives in a custom hook driving all telemetry; theme mapping (status → colors) and audio alarm hook are separate modules.
- This lucide version lacks `EyeClosed` — used `EyeOff` instead.
- Shared `Alert` and `ScenarioSpec` types centralized in a types file.
- Audio alarm beeps on High Drowsiness/Microsleep; mute toggle in navbar.
- Camera panel styled as placeholder, ready to swap in real stream.

## Open questions & assumptions

- Python backend/stream format and endpoint not yet defined (MJPEG vs WebRTC?).
- Whether alert persistence schema will need score snapshots or model-level breakdowns later.
- Ambient glow color for LOOKING AWAY (Slate vs Cyan) — currently both mentioned; verify final choice in theme mapping.