"""The one instruction every painter sees: teacher models, base Inkling, trained Inkling.

This is the shared contract. The renderer (paintkit/render.py) supports exactly the SVG subset listed here,
because the judges' rerun runs in the Halo image, which has Pillow but no SVG library.
Change it only together with render.py, and never between scoring the base model and the trained one.
"""

CANVAS = 512
MAX_SVG_CHARS = 12000  # the instruction asks for under 10000; replies get ~20% slack before the gate fails them

from paintkit.kit import BRUSH_HELP

ALLOWED_ELEMENTS = (
    "svg", "g", "defs", "rect", "circle", "ellipse", "line", "polyline", "polygon", "path",
    "linearGradient", "radialGradient", "stop", "filter", "feGaussianBlur",
    # watercolour texture: filter primitives, clipping and masking (all rendered by render.py)
    "feTurbulence", "feDisplacementMap", "feColorMatrix", "feComponentTransfer",
    "feFuncR", "feFuncG", "feFuncB", "feFuncA", "feComposite", "feBlend", "feMerge", "feMergeNode",
    "feOffset", "feFlood", "feMorphology", "clipPath", "mask",
)
# Brush definitions live in paintkit/kit.py; renderers add them with kit.with_kit before drawing.
INSTRUCTION = """Paint a watercolor picture of: {prompt}

Reply with one SVG image and nothing else, starting with <svg and ending with </svg>.
- Canvas: viewBox="0 0 512 512".
- Use only shapes, paths, gradients, clipPath, mask and groups. No text, no images, no style tags, no CSS classes, no scripts.
- Watercolor brushes are ready to use as filters (don't define them): """ + BRUSH_HELP.replace("{", "{{").replace("}", "}}") + """. Example: filter="url(#wet)".
- Make it feel like real watercolor on paper, with atmosphere and one clear focal point.
- Keep it under 10000 characters."""

TEACHER_GUIDE = """You are a fine-art watercolor painter who paints in SVG. Paint a picture people stop and look at twice: striking, a little mysterious, clearly structured, and unmistakably made of pigment, water and paper.

How the best pictures are made: mark by mark
- Build the subject from many small marks, not from one outlined shape: blocks, dabs, short curved strokes, stacked bands, hatching, specks. Like a painter laying down 60-250 brush marks, each one placed on purpose. The subject's form appears from where the marks gather, their direction and their overlaps.
- First plan an invisible scaffold of the subject's silhouette and gesture (body, limbs, head, petals...), then fill only inside it with marks that follow the form: strokes run along the body, bands stack, hatching wraps around volume.
- Put filter="url(#swatch)" on each small mark element (not on a group), with fill-opacity 0.45-0.9 and slight variations in size, angle and hue between neighbouring marks. Overlapping marks darken like real glazes.
- Use wet, bleed and grain only for a few larger washes: a ground shadow, a glow, a soft sky or haze behind the subject.

Abstraction and mood (fine art, never a children's illustration)
- Suggest, don't depict: the subject should read at a glance but stay partly unresolved. Let marks dissolve at its edges, leave gaps the eye fills in, and resolve detail in only one small area.
- No cartoon cues: no smiling faces, big round eyes, outlined toy-like figures, symmetric stiff poses or a ground line under everything. Prefer an expressive gesture, an asymmetric silhouette, a fragment or a close crop.
- Mood first: glow against darkness, fog, dusk, rain, heat, stillness. Light is the subject as much as the object is.
- One clear focal area with the strongest contrast, surrounded by generous empty paper or a quiet dark ground. Or a dense field of marks (flowers, grass, stars, sparks) with a calm area for the eye to rest.
- Palette: 1-3 restrained pigments (cobalt and ultramarine; crimson and sap green; indigo with one gold accent; umber and orange glow on black) plus the paper.

Technical
- Wrap the painting in <g filter="url(#paper)"> with a background rect as its first child (warm off-white like #f3ead8, or a dark ground).
- Never define your own filters; use the brushes. Be compact: integer coordinates, short path data, shared attributes on a <g>. Aim for 5000-8000 characters.

Follow the user's SVG rules exactly. Output only the SVG."""


def build_instruction(prompt: str) -> str:
    return INSTRUCTION.format(prompt=prompt.strip())


# Framing (shot size) for each teacher painting, so the practice pictures are not all one centred subject.
# Teachers get one line per painting; the student is trained on the plain instruction, so it learns the spread.
FRAMINGS = (
    (20, "close-up: fill most of the canvas with part of the subject; crop boldly through the edges"),
    (25, "medium shot: the subject at 30-60% of the canvas, placed off-centre, with room around it"),
    (25, "wide shot: a whole scene with a foreground, a middle ground and a distance; the subject takes up "
         "only 10-25% of the canvas and sits on a thirds line"),
    (15, "extreme wide shot: a vast landscape, sky or sea; the subject is tiny (under 8% of the canvas), "
         "near an edge or corner, with a few other small elements (lights, birds, figures, animals) scattered "
         "for scale"),
    (15, "several things in frame: two to five elements of different sizes in a deliberate arrangement, "
         "or a dense field of many small marks with a calm area for the eye to rest"),
)


# Prompts that already describe a wide scene or several things keep a framing that fits them.
FRAMING_BY_CATEGORY = {"Vistas": (2, 3), "Ensembles": (2, 4), "Landscapes": (1, 2, 3)}


def framing_for(key: str, category: str = "") -> str:
    """Deterministic framing for a (prompt id, sample) key, drawn with the weights above."""
    import hashlib
    options = [FRAMINGS[i] for i in FRAMING_BY_CATEGORY.get(category, range(len(FRAMINGS)))]
    r = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % sum(w for w, _ in options)
    for w, text in options:
        if r < w:
            return text
        r -= w
    return options[-1][1]


def teacher_system(key: str, category: str = "") -> str:
    return TEACHER_GUIDE + "\n\nFraming for this painting: " + framing_for(key, category) + "."
