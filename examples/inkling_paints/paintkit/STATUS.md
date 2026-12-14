# paintkit status (2026-12-13, worker hand-off; filters/clip/mask added same day)

## Works (tested)
- `render.py`: full prompt.py subset, pure numpy+Pillow. 3x supersampled vectorised winding-number rasteriser
  (nonzero/evenodd), strokes (caps/joins/miter), gradients (obb/userSpace, href, transform, focal radial,
  spread), feGaussianBlur on element/group layers with filter-region clipping, group opacity isolation.
  Unknown elements skipped and counted. DOCTYPE/ENTITY refused, 200k char cap, element/point/depth caps,
  inf/nan sanitised (4,500 fuzz cases: only RenderError raised).
- Fidelity vs resvg-py 0.5.0 on 27 hand-written fixtures: mean abs pixel diff 0.11/255 (median 0.07,
  max 0.67 on blurred scenes); a 3.9 KB watercolour-like SVG: 0.89. Grid: `tests/out/compare.png`
  (rerun: `.venv/bin/python -m paintkit.tests.compare_reference`).
- Speed (M-series CPU): fixtures avg 15 ms; 3.9 KB SVG with 14 blurred paths ~110 ms.
- **Watercolour texture (new):** `render.py` runs a real filter graph (in/in2/result, SourceGraphic, SourceAlpha;
  unknown refs -> previous result) on the device-pixel crop of the filter region (x/y/width/height,
  filterUnits obb/userSpace, primitiveUnits, primitive subregions as axis-aligned boxes), in linearRGB (default)
  or sRGB with 8-bit LUT conversions like resvg. Pixel maths in `filters.py` (pure numpy): feTurbulence = the
  SVG 1.1 s15.24 reference C code (RNG, lattice, gradients) ported exactly and vectorised (bit-exact vs resvg
  alpha), feDisplacementMap, feColorMatrix (matrix/saturate/hueRotate/luminanceToAlpha), feComponentTransfer
  (identity/table/discrete/linear/gamma), feComposite (over/in/out/atop/xor/arithmetic), feBlend (normal,
  multiply, screen, darken, lighten, overlay, hard/soft-light, difference, exclusion, dodge, burn), feMerge,
  feOffset, feFlood, feMorphology, feGaussianBlur mid-chain. `<clipPath>` (units, transform, clip-rule, nested
  clip-path) and `<mask>` (luminance, maskUnits/maskContentUnits, region) on elements and groups, in SVG order
  filter -> clip -> mask -> opacity. resvg rules copied: missing clip/mask ref = ignored, wrong-kind ref or
  empty filter = element hidden, offset truncates, seed truncates, saturate clamped to 0..1.
- **resvg bug, deliberately NOT copied:** resvg-py 0.5.0 applies feDisplacementMap `scale` twice (offset =
  scale^2*(C-.5)*ts; verified with floods). We use the spec/browser formula. `render.RESVG_DISPLACEMENT_COMPAT=True`
  reproduces the bug (then displacement fixtures match resvg at 0.002-0.47/255); the comparison feeds resvg
  sqrt(scale) so its output is the spec-correct reference.
- Filter fidelity: 24 hand-written fixtures (`tests/filter_fixtures.py`: paper grain, wet edges, granulation,
  clip silhouettes, mask fades, 4-6 primitive chains, blend modes, rotated/transformed groups, a full painting):
  mean 0.19/255, max 0.60 (arithmetic composite: 8-bit rounding). Grid: `tests/out/filters_compare.png`
  (rerun: `.venv/bin/python -m paintkit.tests.compare_reference --filters`). Basic fixtures improved to max 0.48.
- **Deliberate approximation (speed, for the kit `swatch` brush on 100-300 marks):** a filter's working region
  is its filter region intersected with the device bbox of the painted source (incl. stroke) expanded by
  `FILTER_MARGIN` = 64 user units. It differs from the spec only where a filter's output reaches > 64 units
  beyond its source: a bare feFlood/feTurbulence result, a big feOffset, or long tails (kit `bleed`:
  displacement 50 + blur 9 can reach ~77 units; the cut tail is faint). Zero-width/height bboxes (straight lines)
  with objectBoundingBox filter units use that margin box instead of vanishing. Fidelity on all fixtures unchanged.
- feTurbulence cache (exact): noise depends only on (pixel - translate)/scale, so it is cached per document by
  (type, baseFrequency, numOctaves, seed, stitchTiles, scale, sub-pixel part of the translation) in 128 px
  tiles indexed by pixel - floor(translate); marks placed with integer translate() share it. First use of a
  key computes just the crop (one-off sub-pixel offsets, e.g. marks inside rotated groups); later uses tile.
  Noise is computed in row bands on up to 4 threads (identical output).
- Filter speed (Apple M5): out1.jsonl (12 rows, 17-90 filtered marks, 3-11.6 K chars): 0.20-0.87 s
  (single-threaded 0.30-1.35 s). 300 swatch marks: 0.58 s plain / 0.79 s in a rotated group; adversarial
  300 marks each with its own fractional translate+rotate inside a rotated group (38 K chars): 2.06 s
  (1 thread: 2.93 s). 6 KB 4-filter painting ~0.2 s.
- Limits: numOctaves clamped to 10 (warning), baseFrequency <= 1000, <= 32 primitives per filter, filter regions
  clipped to the canvas, a per-document filter work budget (400M weighted px-ops, ~4 s; real 300-mark
  paintings use 50-290M) -> RenderError; clip/mask
  cycles and depth guarded. Structure-aware fuzz (4,800 mutated filter/clip/mask docs): only RenderError,
  no NaN/RuntimeWarnings, worst 0.24 s.
- `prompt.ALLOWED_ELEMENTS` includes the 17 new element names, so gates allow them. **INSTRUCTION and
  TEACHER_GUIDE were not changed** (still say "filter with feGaussianBlur"): coordinator to update (comment in prompt.py).
- `gates.py`, `select_best.py` (rows carry `"reasoning_effort": "none"`), `score.py`.
- `pytest paintkit/tests`: 126 passed (incl. `test_filters.py`: unit, resvg fidelity (skips without resvg_py), limits, fuzz, speed).
- `select` scorer (LAION ViT-L/14) downloaded and verified: 12/12 image-caption retrieval on fixtures;
  select_best end-to-end on synthetic rows kept 12/12 correct, rejected mismatches and empty replies.

## Gaps / TODO
1. **Eval scorer weights not fully downloaded.** google/siglip2-so400m-patch14-384 stopped at ~2.9/4.5 GB
   (download killed for shutdown; HF resumes). Resume with the snapshot_download command (allow_patterns
   `*.json *.safetensors *.txt tokenizer.model`, revision in MODELS.md). Then run
   `.venv/bin/python -m paintkit.tests.template_probe eval eval-base` to (a) verify the SigLIP 2 code path
   (lowercase, max_length=64 padding, get_*_features output under transformers 5) and (b) choose the eval
   template; current default is the bare prompt ("{prompt}"), not yet confirmed empirically.
   The probe on select showed: bare 11/12 i2t, margin .183; "a watercolor painting of" 12/12, margin .162.
2. Headline score = 100 * cosine (clipped at 0; gate failures = 0). SigLIP's sigmoid prob is reported in
   details but not the headline (it's very compressed near 0 for most pairs). Revisit after (1).
3. `select_best --min-score` default 22 (100*cos, select scorer) is a guess: fixture matches ~26, mismatches
   ~10. Set it from the real score histogram (stats json has quantiles).
4. Renderer approximations: blur sigma, morphology radius, displacement scale and turbulence sampling under
   rotation/skew use axis scales (as resvg does); filter region and primitive subregions are the axis-aligned
   device box of the transformed rect; stitchTiles ignored; feBlend hue/saturation/color/luminosity fall back
   to normal; clipPath children: basic shapes only (g/use/text inside clipPath skipped + counted);
   mask-type=alpha not handled (luminance only); BackgroundImage
   / FillPaint inputs = SourceGraphic (resvg does the same); feImage/feTile/lighting/feConvolveMatrix/
   feDropShadow unsupported (input passed through, counted); nested `<svg>` treated as a plain group; stroke
   dashes not supported; 3x supersampling gives 10 coverage levels.
5. The eval command must ensure the model cache is available offline in the judges' image (HF download of
   the pinned revision at eval time, no token) — not done here.
