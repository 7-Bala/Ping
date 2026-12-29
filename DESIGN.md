# Ping — Design System & Minimal Stage Contract

Visual and interaction contract for Ping's **Animated Fluent Emoji + Apple Memoji Studio Gradient** stage, inspired by the full-bleed simplicity of `os6/nocamera`.

## 1. Visual Philosophy

- **The viewport is the instrument.** Full-bleed luminous Apple Memoji radial-studio gradients frame a single iconic animated yellow emoji — zero WebGL bloat, zero dashboard clutter, generous negative space.
- **No uncanny anatomy.** Ultrasonic sonar senses motion, presence, proximity, and breathing phase rather than facial identity; expressive yellow animated hands communicate state instantaneously and warmly.
- **Cohesive vendored asset pack.** All 10 state animations are vendored locally in `web/public/emojis/` from Microsoft's **Animated Fluent Emojis** (`MIT License`, see [ATTRIBUTION.md](./web/public/emojis/ATTRIBUTION.md)) via `web/scripts/fetch-emojis.mjs`. Zero runtime CDN dependencies, zero AI-drawn SVG hands, zero mixed 2D/3D packs.
- **Restrained surface chrome.** No border clutter or floating card noise on the main stage. Translucent blur (`backdrop-filter`) is reserved strictly for the transient Memoji Background Colour popover when opened.

## 2. Apple Memoji Studio Gradients

Every background uses the radial studio recipe:

```css
radial-gradient(circle at 50% 34%, var(--g-top) 0%, var(--g-mid) 54%, var(--g-bottom) 100%)
```

Two stacked background layers cross-fade smoothly (`~500 ms` ease) whenever the gradient changes so transitions never snap.

### Auto State-Reactive Gradients (Paired for Yellow Hand Contrast)
| State | Gradient Name | Top → Mid → Bottom | Emoji Asset |
| --- | --- | --- | --- |
| `idle` (seated) | Studio Slate | `#A6B0B9` → `#7A8590` → `#59636D` | `idle.png` (Hand with Fingers Splayed) |
| `absent` (sleeping / `leaving`) | Night Charcoal | `#4C515E` → `#323640` → `#1E2027` | `absent.png` (Sleeping Face) |
| `wave` | Royal Blue | `#5CB2F8` → `#2F86E0` → `#185BB5` | `wave.png` (Waving Hand) |
| `push` | Coral Red | `#FA7E5E` → `#E25034` → `#B92D1A` | `push.png` (Raised Hand) |
| `pull` | Emerald Green | `#6BC97A` → `#3E9E52` → `#227335` | `pull.png` (Palm Up Hand) |
| `hold` | Rich Purple | `#B684EB` → `#8554C4` → `#573094` | `hold.png` (Raised Back of Hand) |
| `double_tap` | Deep Cobalt | `#6780ED` → `#4056C6` → `#25348E` | `double_tap.png` (Index Pointing Up) |
| `orbit` | Magenta Rose | `#E676C6` → `#C24A9E` → `#8E2971` | `orbit.png` (OK Hand) |
| `swipe` | Crisp Teal | `#63C4B8` → `#35968E` → `#1D6B67` | `swipe.png` (Backhand Index Pointing Right) |
| `calibrating` | Warm Espresso | `#A47F57` → `#775432` → `#4D331B` | `calibrating.png` (Ear) |

### Manual Colour Picker (`T` cycles, click opens 4×3 popover)
`Auto (Reactive)` plus 12 circular swatches: `Studio`, `Royal`, `Teal`, `Emerald`, `Purple`, `Magenta`, `Coral`, `Cobalt`, `Sky`, `Warm Sand`, `Espresso`, and `Charcoal`.

### Automatic Ink Polarity
- Rich/dark studio gradients use crisp `#FFFFFF` primary ink and `rgba(255, 255, 255, 0.78)` secondary ink.
- Light swatches (`Sky`, `Warm Sand`) flip cleanly to `#1D1D1F` primary ink and `#4B4B50` secondary ink.

## 3. Hero Sizing & Motion Choreography

- **Hero emoji:** Centered `clamp(160px, 28vmin, 256px)` with `filter: drop-shadow(0 24px 38px rgba(0, 0, 0, 0.22))`.
- **Spring physics:** All transforms (`translate3d`, `scale`, `rotate`) run inside `requestAnimationFrame` via the second-order damped spring solver (`src/utils/springs.ts`, clamped `dt <= 0.05`, zero `setState` per frame).
- **State swap:** Elastic pop cross-fade (`0.78 → 1.03 → 1.0` scale spring + `~220 ms` opacity fade).
- **Biometric & depth coupling:** Continuous `breathingPhase` scale (`1.00 → 1.035`) while seated; continuous `handCm` parallax (`+6%` near `15 cm`, neutral at `50 cm`).
- **Room adaptation:** Centered `1.5 px` hairline `CalibrationRing` (`min(360px, 54vmin)`) frames `calibrating.png` cleanly and pulses once on completion.

## 4. Typography & Stage Chrome

- **Font stack:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", sans-serif` with `font-variant-numeric: tabular-nums` on numeric telemetry.
- **Top-left:** `Ping` wordmark (`15px`, semibold) + `6px` status dot (muted = simulator, emerald = live WS, amber = calibrating).
- **Top-right:** Minimal flat triggers — `Colour` swatch dot (`T`), `Adapt Room` (`C`), `Sonar` proof drawer (`D`), `Fullscreen` (`F`).
- **Below hero:** Single quiet state title (`Waving`, `Listening…`, `Idle`) hidden when sleeping or fullscreen-idle.
- **Bottom-left:** Quiet tabular readout (`46 cm · 14.2 BPM · 14 ms`).
- **Fullscreen idle:** After `2.0 s` without pointer activity in fullscreen, all chrome fades smoothly to `opacity: 0` (`pointer-events: none`).
- **Hidden drawers (closed by default):** Raw Sonar Proof Drawer (`D`) and Dev Simulator Bar (`H`).

## 5. Keyboard Shortcuts

- `1`–`8`: `idle`, `wave`, `push`, `pull`, `hold`, `double_tap`, `orbit`, `swipe`
- `0`: toggle `absent` ↔ `seated` sleep/wake
- `C`: run 5 s room calibration (`Adapt Room`)
- `D`: toggle Raw Sonar Proof Drawer
- `H`: toggle hidden Dev Simulator Bar
- `T`: cycle Memoji background gradient
- `F`: toggle native Fullscreen (`Esc` exits)
