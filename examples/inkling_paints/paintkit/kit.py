"""The watercolor brush kit: a fixed set of tuned SVG filters that every painter can use by id.

Painters write `filter="url(#wet)"` and the like without defining the filters. Before rendering, `with_kit`
adds the definitions of every kit brush the SVG references and does not define itself. It works like a brush
library imported by painting code: the picture stays short, and the paint looks like paint.
The same kit is used for teacher pictures, base-model pictures and trained-model pictures.
"""

import re

# Each brush is a <filter> body; ids are the names painters use.
BRUSHES = {
    # Swatch: for small marks (dabs, short strokes, blocks, hatching): mottled pigment and a darker dried edge,
    # with only a slight wobble so the mark keeps its shape. Build subjects from many of these.
    "swatch": """<filter id="swatch" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.09" numOctaves="3" seed="13" result="n"/>
<feDisplacementMap in="SourceGraphic" in2="n" scale="5" xChannelSelector="R" yChannelSelector="G" result="d"/>
<feTurbulence type="fractalNoise" baseFrequency="0.07" numOctaves="4" seed="21" result="m"/>
<feColorMatrix in="m" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1.6 0 0 0 -0.3" result="ma"/>
<feComposite in="d" in2="ma" operator="in" result="mot"/>
<feMorphology in="d" operator="erode" radius="1.1" result="e"/>
<feComposite in="d" in2="e" operator="out" result="ring"/>
<feColorMatrix in="ring" type="matrix" values="0.6 0 0 0 0 0 0.6 0 0 0 0 0 0.6 0 0 0 0 0 0.75 0" result="edge"/>
<feMerge><feMergeNode in="mot"/><feMergeNode in="edge"/></feMerge>
</filter>""",
    # Wet edge: the wash wobbles like water and pigment pools darker along its edge.
    "wet": """<filter id="wet" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="4" seed="7" result="n"/>
<feDisplacementMap in="SourceGraphic" in2="n" scale="49" xChannelSelector="R" yChannelSelector="G" result="d"/>
<feGaussianBlur in="d" stdDeviation="0.7" result="s"/>
<feMorphology in="s" operator="erode" radius="1.6" result="e"/>
<feComposite in="s" in2="e" operator="out" result="ring"/>
<feColorMatrix in="ring" type="matrix" values="0.55 0 0 0 0 0 0.55 0 0 0 0 0 0.55 0 0 0 0 0 0.45 0" result="edge"/>
<feMerge><feMergeNode in="s"/><feMergeNode in="edge"/></feMerge>
</filter>""",
    # Soft bleed: wet-in-wet, the colour spreads and softens (skies, fog, distant hills, glows).
    "bleed": """<filter id="bleed" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.015" numOctaves="2" seed="3" result="n"/>
<feDisplacementMap in="SourceGraphic" in2="n" scale="100" xChannelSelector="R" yChannelSelector="G" result="d"/>
<feGaussianBlur in="d" stdDeviation="9"/>
</filter>""",
    # Granulating pigment: a wet-edged wash whose pigment settles into fine grains.
    "grain": """<filter id="grain" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="4" seed="11" result="n"/>
<feDisplacementMap in="SourceGraphic" in2="n" scale="49" xChannelSelector="R" yChannelSelector="G" result="d"/>
<feTurbulence type="fractalNoise" baseFrequency="0.35" numOctaves="3" seed="5" result="g"/>
<feColorMatrix in="g" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1.3 0 0 0 -0.25" result="ga"/>
<feComposite in="d" in2="ga" operator="in" result="gr"/>
<feGaussianBlur in="d" stdDeviation="0.6" result="soft"/>
<feComponentTransfer in="soft" result="thin"><feFuncA type="linear" slope="0.6"/></feComponentTransfer>
<feMerge><feMergeNode in="thin"/><feMergeNode in="gr"/></feMerge>
</filter>""",
    # Dry brush: broken, streaky marks where the brush skips over the paper's tooth.
    "dry": """<filter id="dry" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.9 0.06" numOctaves="2" seed="2" result="n"/>
<feColorMatrix in="n" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2.4 0 0 0 -0.9" result="m"/>
<feComposite in="SourceGraphic" in2="m" operator="in"/>
</filter>""",
    # Paper: put it on one group that holds the whole painting; adds the paper's grain and texture.
    "paper": """<filter id="paper" filterUnits="userSpaceOnUse" x="-64" y="-64" width="640" height="640" color-interpolation-filters="sRGB">
<feTurbulence type="fractalNoise" baseFrequency="0.7" numOctaves="3" seed="9" result="n"/>
<feColorMatrix in="n" type="matrix" values="0 0 0 0 0.93 0 0 0 0 0.9 0 0 0 0 0.84 0.6 0 0 0 -0.12" result="speck"/>
<feTurbulence type="fractalNoise" baseFrequency="0.012" numOctaves="2" seed="4" result="m"/>
<feColorMatrix in="m" type="matrix" values="0 0 0 0 0.9 0 0 0 0 0.86 0 0 0 0 0.78 0.5 0 0 0 -0.18" result="mott"/>
<feBlend in="SourceGraphic" in2="speck" mode="multiply" result="a"/>
<feBlend in="a" in2="mott" mode="multiply" result="b"/>
<feComposite in="b" in2="SourceGraphic" operator="in"/>
</filter>""",
}

BRUSH_HELP = (
    "swatch (small marks: dabs, short strokes, blocks, hatching, with mottled pigment and a dark dried edge; build subjects from many of these), wet (wash with a wobbly, darker pooled edge), bleed (soft wet-in-wet spread for skies, fog, glows), "
    "grain (granulating pigment wash), dry (broken dry-brush streaks), paper (on one group around the whole "
    "painting: paper grain)"
)

_REF = re.compile(r'url\(\s*#([A-Za-z_][\w-]*)\s*\)')
_ID = re.compile(r'\bid\s*=\s*["\']([^"\']+)["\']')


def with_kit(svg: str) -> str:
    """Return the SVG with definitions added for every kit brush it references but does not define."""
    used = set(_REF.findall(svg)) & BRUSHES.keys()
    missing = sorted(used - set(_ID.findall(svg)))
    if not missing:
        return svg
    defs = "<defs>" + "".join(BRUSHES[b] for b in missing) + "</defs>"
    m = re.search(r"<svg\b[^>]*>", svg)
    if not m:
        return svg
    return svg[: m.end()] + defs + svg[m.end():]
