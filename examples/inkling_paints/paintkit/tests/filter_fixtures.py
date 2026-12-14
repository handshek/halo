"""Hand-written watercolour-recipe SVGs for filters, clipping and masking. Test fixtures only: never training
or eval data. Each one is compared against resvg by paintkit.tests.compare_reference --filters."""

from paintkit.tests.fixtures import H, E


def _s(body):
    return H + body + E


PAPER = '<rect width="512" height="512" fill="#f4ecd8"/>'
WASHES = ('<ellipse cx="190" cy="230" rx="150" ry="110" fill="#5b8fb9" fill-opacity="0.55"/>'
          '<ellipse cx="320" cy="300" rx="140" ry="100" fill="#d9825b" fill-opacity="0.5"/>'
          '<path d="M60 420 C 150 360 300 470 460 400 L 460 480 L 60 480 Z" fill="#6a994e" fill-opacity="0.6"/>')

# fractal noise -> grey grain with alpha -> multiplied over the painting
GRAIN = ('<filter id="paper" x="0" y="0" width="100%" height="100%">'
         '<feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="3" seed="4" result="noise"/>'
         '<feColorMatrix in="noise" type="matrix" values="0 0 0 0 0.45  0 0 0 0 0.4  0 0 0 0 0.35  0 0 0 -1.2 1.1" result="grain"/>'
         '<feBlend in="SourceGraphic" in2="grain" mode="multiply"/></filter>')

FILTER_FIXTURES = {
    "paper_grain_multiply": _s('<defs>' + GRAIN + '</defs><g filter="url(#paper)">' + PAPER + WASHES + '</g>'),

    "paper_grain_saturate0": _s(
        '<defs><filter id="p" x="0" y="0" width="1" height="1">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.04 0.06" numOctaves="5" seed="11"/>'
        '<feColorMatrix type="saturate" values="0"/>'
        '<feComponentTransfer><feFuncA type="linear" slope="0" intercept="0.35"/></feComponentTransfer>'
        '<feBlend in="SourceGraphic" mode="multiply"/></filter></defs>'
        '<g filter="url(#p)">' + PAPER + WASHES + '</g>'),

    "wet_edges_displace": _s(
        PAPER + '<defs><filter id="wet" x="-20%" y="-20%" width="140%" height="140%">'
        '<feTurbulence type="turbulence" baseFrequency="0.03" numOctaves="3" seed="2" result="t"/>'
        '<feDisplacementMap in="SourceGraphic" in2="t" scale="24" xChannelSelector="R" yChannelSelector="G"/></filter></defs>'
        '<ellipse cx="256" cy="230" rx="170" ry="120" fill="#3d6fa3" fill-opacity="0.6" filter="url(#wet)"/>'
        '<circle cx="300" cy="320" r="90" fill="#c8553d" fill-opacity="0.55" filter="url(#wet)"/>'),

    "wet_edges_fractal_blur": _s(
        PAPER + '<defs><filter id="bleed" x="-25%" y="-25%" width="150%" height="150%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.02" numOctaves="4" seed="9" result="n"/>'
        '<feDisplacementMap in="SourceGraphic" in2="n" scale="40" xChannelSelector="B" yChannelSelector="A" result="d"/>'
        '<feGaussianBlur in="d" stdDeviation="2.5"/></filter></defs>'
        '<path d="M120 140 C 200 60 360 90 400 200 S 330 420 210 380 S 60 230 120 140 Z" fill="#7d5ba6" '
        'fill-opacity="0.55" filter="url(#bleed)"/>'),

    "granulation_alpha_table": _s(
        PAPER + '<defs><filter id="gran" x="0" y="0" width="1" height="1">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.35" numOctaves="2" seed="5" result="n"/>'
        '<feComponentTransfer in="n" result="speck"><feFuncA type="table" tableValues="0 0 0.2 0.9 1"/></feComponentTransfer>'
        '<feComposite in="SourceGraphic" in2="speck" operator="in"/></filter></defs>'
        '<rect x="40" y="60" width="430" height="200" rx="40" fill="#2f5d8a" fill-opacity="0.8" filter="url(#gran)"/>'
        '<ellipse cx="256" cy="380" rx="200" ry="90" fill="#8a4b2f" fill-opacity="0.7" filter="url(#gran)"/>'),

    "granulation_discrete_out": _s(
        PAPER + '<defs><filter id="g2" x="0" y="0" width="1" height="1">'
        '<feTurbulence baseFrequency="0.12" numOctaves="2" seed="21" result="n"/>'
        '<feComponentTransfer in="n" result="holes"><feFuncA type="discrete" tableValues="0 0 1"/></feComponentTransfer>'
        '<feComposite in="SourceGraphic" in2="holes" operator="out"/></filter></defs>'
        '<path d="M40 300 Q 140 120 260 260 T 480 240 L 480 470 L 40 470 Z" fill="#3a7d44" filter="url(#g2)"/>'),

    "pigment_gamma_transfer": _s(
        '<defs><filter id="g" x="0" y="0" width="1" height="1">'
        '<feComponentTransfer><feFuncR type="gamma" amplitude="1.1" exponent="1.6" offset="0"/>'
        '<feFuncG type="linear" slope="0.9" intercept="0.02"/><feFuncB type="table" tableValues="0.1 0.5 0.9"/>'
        '<feFuncA type="identity"/></feComponentTransfer></filter></defs>'
        '<g filter="url(#g)">' + PAPER + WASHES + '</g>'),

    "clip_silhouette_washes": _s(
        PAPER + '<defs><clipPath id="fox"><path d="M120 400 C 100 300 150 200 230 170 L 250 90 L 290 160 '
        'L 340 100 L 345 190 C 420 240 430 360 380 420 Z"/></clipPath></defs>'
        '<g clip-path="url(#fox)"><rect width="512" height="512" fill="#e9a25f" fill-opacity="0.6"/>'
        '<ellipse cx="200" cy="350" rx="160" ry="90" fill="#c2551d" fill-opacity="0.5"/>'
        '<circle cx="330" cy="180" r="70" fill="#f7d39a" fill-opacity="0.7"/>'
        '<path d="M0 300 L512 360 L512 512 L0 512 Z" fill="#7a3410" fill-opacity="0.3"/></g>'),

    "clip_obb_evenodd_group": _s(
        PAPER + '<defs><clipPath id="ring" clipPathUnits="objectBoundingBox">'
        '<path d="M0.5 0 A0.5 0.5 0 1 1 0.5 1 A0.5 0.5 0 1 1 0.5 0 Z M0.5 0.25 A0.25 0.25 0 1 0 0.5 0.75 '
        'A0.25 0.25 0 1 0 0.5 0.25 Z" clip-rule="evenodd"/></clipPath>'
        '<clipPath id="half" transform="rotate(20 256 256)"><rect x="0" y="0" width="512" height="300"/></clipPath></defs>'
        '<g clip-path="url(#ring)"><rect x="60" y="60" width="300" height="300" fill="#4062bb"/>'
        '<circle cx="300" cy="300" r="120" fill="#f45b69" fill-opacity="0.7"/></g>'
        '<ellipse cx="330" cy="330" rx="160" ry="140" fill="#59c3c3" fill-opacity="0.6" clip-path="url(#half)"/>'),

    "mask_gradient_fade": _s(
        PAPER + '<defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="white"/><stop offset="1" stop-color="black"/></linearGradient>'
        '<mask id="m" x="0" y="0" width="1" height="1" maskContentUnits="objectBoundingBox">'
        '<rect width="1" height="1" fill="url(#fade)"/></mask></defs>'
        '<g mask="url(#m)"><rect x="30" y="40" width="450" height="300" fill="#2b6f9e" fill-opacity="0.8"/>'
        '<ellipse cx="256" cy="200" rx="180" ry="70" fill="#9fd3e6" fill-opacity="0.6"/></g>'),

    "mask_radial_vignette": _s(
        '<defs><radialGradient id="rg"><stop offset="0.4" stop-color="#fff"/><stop offset="1" stop-color="#000"/></radialGradient>'
        '<mask id="v" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">'
        '<circle cx="256" cy="256" r="250" fill="url(#rg)"/><rect x="0" y="440" width="512" height="72" fill="#888"/></mask></defs>'
        + PAPER + '<g mask="url(#v)">' + WASHES + '<rect width="512" height="512" fill="#e0b36a" fill-opacity="0.3"/></g>'),

    "chain_bleed_5": _s(
        PAPER + '<defs><filter id="c5" x="-20%" y="-20%" width="140%" height="140%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.025" numOctaves="3" seed="3" result="n"/>'
        '<feDisplacementMap in="SourceGraphic" in2="n" scale="30" xChannelSelector="R" yChannelSelector="B" result="d"/>'
        '<feMorphology in="d" operator="dilate" radius="2" result="fat"/>'
        '<feGaussianBlur in="fat" stdDeviation="4" result="halo"/>'
        '<feMerge><feMergeNode in="halo"/><feMergeNode in="d"/></feMerge></filter></defs>'
        '<path d="M100 380 C 140 200 250 120 400 160 C 330 250 300 330 100 380 Z" fill="#b5446e" fill-opacity="0.5" filter="url(#c5)"/>'),

    "chain_flood_offset_blend_6": _s(
        PAPER + '<defs><filter id="c6" x="-10%" y="-10%" width="130%" height="130%">'
        '<feFlood flood-color="#1d3557" flood-opacity="0.6" result="ink"/>'
        '<feComposite in="ink" in2="SourceAlpha" operator="in" result="shadow"/>'
        '<feOffset in="shadow" dx="9" dy="7" result="moved"/>'
        '<feGaussianBlur in="moved" stdDeviation="3" result="soft"/>'
        '<feColorMatrix in="SourceGraphic" type="hueRotate" values="40" result="shift"/>'
        '<feBlend in="shift" in2="soft" mode="screen"/></filter></defs>'
        '<g filter="url(#c6)"><circle cx="200" cy="220" r="100" fill="#e76f51" fill-opacity="0.8"/>'
        '<rect x="230" y="230" width="180" height="150" rx="30" fill="#2a9d8f" fill-opacity="0.7"/></g>'),

    "luminance_to_alpha_stain": _s(
        PAPER + '<defs><radialGradient id="r"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#222"/></radialGradient>'
        '<filter id="l" x="0" y="0" width="1" height="1"><feColorMatrix type="luminanceToAlpha" result="a"/>'
        '<feFlood flood-color="#7b2d26"/><feComposite in2="a" operator="in"/></filter></defs>'
        '<rect x="60" y="60" width="392" height="392" fill="url(#r)" filter="url(#l)"/>'),

    "blend_modes_glazes": _s(
        '<defs>'
        + ''.join(f'<filter id="b{i}" x="0" y="0" width="1" height="1"><feFlood flood-color="{c}" flood-opacity="0.7" result="f"/>'
                  f'<feBlend in="f" in2="SourceGraphic" mode="{m}"/></filter>'
                  for i, (m, c) in enumerate([("multiply", "#c44"), ("screen", "#36c"), ("darken", "#4a4"),
                                              ("lighten", "#ec4"), ("overlay", "#94c"), ("normal", "#4cc")]))
        + '<linearGradient id="g"><stop offset="0" stop-color="#204060"/><stop offset="1" stop-color="#f0d0a0"/></linearGradient></defs>'
        + ''.join(f'<rect x="{20 + (i % 3) * 165}" y="{40 + (i // 3) * 230}" width="140" height="200" fill="url(#g)" filter="url(#b{i})"/>'
                  for i in range(6))),

    "composite_arithmetic_wash": _s(
        PAPER + '<defs><filter id="ar" x="0" y="0" width="1" height="1">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="2" seed="8" result="n"/>'
        '<feComposite in="SourceGraphic" in2="n" operator="arithmetic" k1="0.6" k2="0.7" k3="0.1" k4="-0.05"/></filter></defs>'
        '<ellipse cx="256" cy="256" rx="220" ry="180" fill="#5e548e" fill-opacity="0.7" filter="url(#ar)"/>'),

    "morphology_erode_dilate": _s(
        PAPER + '<defs><filter id="er"><feMorphology operator="erode" radius="6"/></filter>'
        '<filter id="di"><feMorphology operator="dilate" radius="3 8"/></filter></defs>'
        '<path d="M60 100 h160 v40 h-120 v40 h80 v40 h-120 z" fill="#264653" filter="url(#er)"/>'
        '<path d="M300 100 l100 50 l-60 30 l90 60 l-150 -20 z" fill="#e9c46a" filter="url(#di)"/>'
        '<g filter="url(#er)"><circle cx="150" cy="380" r="80" fill="#f4a261"/></g>'
        '<g filter="url(#di)"><circle cx="370" cy="380" r="50" fill="#e76f51" fill-opacity="0.7"/></g>'),

    "srgb_chain_and_subregion": _s(
        PAPER + '<defs><filter id="s" filterUnits="userSpaceOnUse" x="20" y="20" width="472" height="472" '
        'color-interpolation-filters="sRGB">'
        '<feTurbulence baseFrequency="0.015 0.04" numOctaves="4" seed="17" x="20" y="20" width="300" height="472" result="t"/>'
        '<feColorMatrix in="t" type="matrix" values="0.2 0 0 0 0.3  0 0.5 0 0 0.3  0 0 0.9 0 0.2  0 0 0 0.9 0" result="tint"/>'
        '<feComposite in="tint" in2="SourceGraphic" operator="atop" result="x"/>'
        '<feComposite in="x" in2="SourceGraphic" operator="xor" result="y"/>'
        '<feMerge><feMergeNode in="SourceGraphic"/><feMergeNode in="y"/></feMerge></filter></defs>'
        '<g filter="url(#s)"><rect x="60" y="60" width="300" height="250" fill="#cdb4db" fill-opacity="0.8"/>'
        '<circle cx="330" cy="330" r="130" fill="#a2d2ff" fill-opacity="0.7"/></g>'),

    "transformed_group_wet": _s(
        PAPER + '<defs><filter id="w" x="-30%" y="-30%" width="160%" height="160%">'
        '<feTurbulence type="turbulence" baseFrequency="0.06" numOctaves="2" seed="1" result="t"/>'
        '<feDisplacementMap in="SourceGraphic" in2="t" scale="10" xChannelSelector="G" yChannelSelector="R"/></filter></defs>'
        '<g transform="translate(60 40) scale(1.6)" filter="url(#w)"><ellipse cx="120" cy="120" rx="90" ry="60" fill="#ef476f" fill-opacity="0.6"/>'
        '<ellipse cx="160" cy="160" rx="70" ry="50" fill="#118ab2" fill-opacity="0.6"/></g>'),
}

FILTER_FIXTURES.update({
    "blend_modes_more": _s(
        '<defs><radialGradient id="g"><stop offset="0" stop-color="#f2e8cf"/><stop offset="1" stop-color="#386641"/></radialGradient>'
        + ''.join(f'<filter id="m{i}" x="0" y="0" width="1" height="1" color-interpolation-filters="{cs}">'
                  f'<feTurbulence type="fractalNoise" baseFrequency="0.03" numOctaves="2" seed="{i}" result="n"/>'
                  f'<feBlend in="n" in2="SourceGraphic" mode="{m}"/></filter>'
                  for i, (m, cs) in enumerate([("hard-light", "sRGB"), ("soft-light", "sRGB"), ("difference", "linearRGB"),
                                               ("exclusion", "sRGB"), ("color-dodge", "sRGB"), ("color-burn", "linearRGB")]))
        + '</defs>'
        + ''.join(f'<rect x="{20 + (i % 3) * 165}" y="{40 + (i // 3) * 230}" width="140" height="200" fill="url(#g)" '
                  f'fill-opacity="0.85" filter="url(#m{i})"/>' for i in range(6))),

    "rotated_group_grain": _s(
        PAPER + '<defs><filter id="rg" x="-10%" y="-10%" width="120%" height="120%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.08" numOctaves="3" seed="12" result="n"/>'
        '<feColorMatrix in="n" type="saturate" values="0.2" result="c"/>'
        '<feComposite in="c" in2="SourceGraphic" operator="in" result="tex"/>'
        '<feBlend in="SourceGraphic" in2="tex" mode="multiply"/></filter></defs>'
        '<g transform="rotate(25 256 256)" filter="url(#rg)"><rect x="130" y="150" width="250" height="200" fill="#bc6c25" fill-opacity="0.8"/>'
        '<circle cx="256" cy="250" r="70" fill="#fefae0" fill-opacity="0.6"/></g>'),

    "nested_clip_and_shape_mask": _s(
        PAPER + '<defs><clipPath id="outer"><circle cx="256" cy="256" r="200"/></clipPath>'
        '<clipPath id="inner" clip-path="url(#outer)"><rect x="100" y="0" width="400" height="330" transform="rotate(-10 256 256)"/></clipPath>'
        '<linearGradient id="lg" x2="1" y2="0"><stop offset="0" stop-color="#000"/><stop offset="0.5" stop-color="#fff"/>'
        '<stop offset="1" stop-color="#333"/></linearGradient>'
        '<mask id="mk"><rect x="0" y="0" width="512" height="512" fill="url(#lg)"/></mask></defs>'
        '<g clip-path="url(#inner)"><rect width="512" height="512" fill="#6d597a" fill-opacity="0.7"/>'
        '<path d="M0 200 C 150 120 350 300 512 180 V 512 H 0 Z" fill="#e56b6f" fill-opacity="0.6"/></g>'
        '<ellipse cx="256" cy="420" rx="230" ry="70" fill="#355070" mask="url(#mk)" transform="translate(0 10)"/>'),

    "watercolor_flower_clip_filter": _s(
        PAPER + '<defs><clipPath id="petals"><g/>'
        + ''.join(f'<ellipse cx="256" cy="170" rx="50" ry="95" transform="rotate({a} 256 256)"/>' for a in range(0, 360, 60))
        + '</clipPath><filter id="bleed" x="-10%" y="-10%" width="120%" height="120%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="3" seed="6" result="n"/>'
        '<feDisplacementMap in="SourceGraphic" in2="n" scale="12" xChannelSelector="R" yChannelSelector="G" result="d"/>'
        '<feGaussianBlur in="d" stdDeviation="0.8" result="b"/>'
        '<feComposite in="b" in2="n" operator="arithmetic" k1="0.3" k2="0.9" k3="0" k4="0"/></filter></defs>'
        '<g filter="url(#bleed)"><g clip-path="url(#petals)"><rect width="512" height="512" fill="#e07a9f" fill-opacity="0.6"/>'
        '<circle cx="256" cy="256" r="150" fill="#9d174d" fill-opacity="0.35"/></g>'
        '<circle cx="256" cy="256" r="38" fill="#f4b942"/></g>'),
})


def full_painting():
    """A ~6 KB watercolour painting using the recipes together (fixture + speed benchmark)."""
    body = (
        '<defs>'
        '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8fb8de"/>'
        '<stop offset="0.6" stop-color="#f3e3c3"/><stop offset="1" stop-color="#f4ecd8"/></linearGradient>'
        '<radialGradient id="sun"><stop offset="0" stop-color="#ffd27a"/><stop offset="1" stop-color="#ffb347" stop-opacity="0"/></radialGradient>'
        '<filter id="paper" x="0" y="0" width="100%" height="100%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.7" numOctaves="3" seed="7" result="n"/>'
        '<feColorMatrix in="n" type="matrix" values="0 0 0 0 0.42 0 0 0 0 0.38 0 0 0 0 0.33 0 0 0 -1.1 1" result="g"/>'
        '<feBlend in="SourceGraphic" in2="g" mode="multiply"/></filter>'
        '<filter id="wet" x="-15%" y="-15%" width="130%" height="130%">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="3" seed="2" result="t"/>'
        '<feDisplacementMap in="SourceGraphic" in2="t" scale="18" xChannelSelector="R" yChannelSelector="G" result="d"/>'
        '<feGaussianBlur in="d" stdDeviation="1.2"/></filter>'
        '<filter id="gran" x="0" y="0" width="1" height="1">'
        '<feTurbulence type="fractalNoise" baseFrequency="0.4" numOctaves="2" seed="5" result="s"/>'
        '<feComponentTransfer in="s" result="a"><feFuncA type="table" tableValues="0 0.1 0.7 1"/></feComponentTransfer>'
        '<feComposite in="SourceGraphic" in2="a" operator="in"/></filter>'
        '<clipPath id="hill"><path d="M0 330 Q 130 250 260 315 T 512 300 V 512 H 0 Z"/></clipPath>'
        '<mask id="fade" x="0" y="0" width="1" height="1"><rect x="0" y="0" width="512" height="512" fill="url(#sky)"/></mask>'
        '</defs>'
        '<g filter="url(#paper)">'
        '<rect width="512" height="512" fill="#f4ecd8"/>'
        '<rect width="512" height="340" fill="url(#sky)" opacity="0.85"/>'
        '<circle cx="380" cy="110" r="85" fill="url(#sun)"/>'
    )
    clouds = ''.join(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="#ffffff" fill-opacity="0.45" filter="url(#wet)"/>'
                     for x, y, rx, ry in [(110, 90, 70, 22), (200, 70, 50, 16), (300, 150, 80, 20)])
    hills = ('<g clip-path="url(#hill)">'
             '<rect y="240" width="512" height="272" fill="#7fa36b" fill-opacity="0.7"/>'
             '<ellipse cx="120" cy="420" rx="200" ry="90" fill="#4f772d" fill-opacity="0.5" filter="url(#gran)"/>'
             '<ellipse cx="400" cy="380" rx="180" ry="70" fill="#90a955" fill-opacity="0.5" filter="url(#gran)"/>'
             '<path d="M0 400 C 120 360 250 430 512 380 V 512 H 0 Z" fill="#31572c" fill-opacity="0.45"/></g>')
    trees = ''.join(
        f'<g transform="translate({x} {y})"><path d="M0 0 q 4 -40 -2 -80" stroke="#5b3a29" stroke-width="5" fill="none"/>'
        f'<ellipse cx="0" cy="-95" rx="34" ry="44" fill="#2d6a4f" fill-opacity="0.65" filter="url(#wet)"/>'
        f'<ellipse cx="-12" cy="-108" rx="16" ry="20" fill="#95d5b2" fill-opacity="0.4"/></g>'
        for x, y in [(90, 400), (150, 420), (430, 370)])
    water = ('<g mask="url(#fade)"><path d="M0 455 C 150 440 300 470 512 450 V 512 H 0 Z" fill="#457b9d" fill-opacity="0.7"/>'
             '<path d="M40 480 h120 M220 470 h160 M330 492 h120" stroke="#f1faee" stroke-width="3" stroke-opacity="0.6"/></g>')
    details = ''.join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#3d2b1f" fill-opacity="0.5"/>'
                      for x, y, r in [(250, 360, 3), (262, 365, 2), (275, 358, 2.5), (300, 370, 2), (320, 362, 3)])
    birds = '<path d="M180 160 q 10 -10 20 0 q 10 -10 20 0 M240 130 q 8 -8 16 0 q 8 -8 16 0" stroke="#33415c" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
    return H + body + clouds + hills + trees + water + details + birds + '</g>' + E


FILTER_FIXTURES["full_painting"] = full_painting()
