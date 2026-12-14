"""Probe: which text template separates matching vs non-matching captions best (fixture renders only)."""
import sys, time
import torch
from paintkit.render import render_svg
from paintkit.tests.fixtures import FIXTURES
from paintkit.score import load, embed_texts, embed_images

PAIRS = {
    "watercolor_scene": "a landscape with green hills, a small tree and the sun",
    "viewbox_scaled": "a red circle with a black triangle outline",
    "circle_ellipse": "a yellow sun, a blue oval and a grey ring",
    "lines_caps": "three thick horizontal stripes",
    "polygon_star_rules": "two red stars",
    "colors": "a grid of colored squares",
    "radial_gradient": "a glossy blue sphere and an orange glow",
    "nested_groups": "a yellow and teal cross",
    "path_cubic_smooth": "a wavy dark blue line",
    "blur_filter": "blurry blue and pink blobs",
    "transforms": "small colorful tilted rectangles",
    "group_opacity": "overlapping translucent red and blue circles",
}
TEMPLATES = ["{prompt}", "a watercolor painting of {prompt}", "a painting of {prompt}"]

def main(model_id):
    model, proc, spec = load(model_id)
    dev = next(model.parameters()).device
    names = list(PAIRS)
    imgs = [render_svg(FIXTURES[n]) for n in names]
    t = time.perf_counter()
    imf = embed_images(imgs, model, proc, spec, dev)
    print(f"{model_id}: {len(imgs)} images in {time.perf_counter()-t:.2f}s on {dev}")
    for tmpl in TEMPLATES:
        tf = embed_texts([tmpl.format(prompt=PAIRS[n]) for n in names], model, proc, spec, dev)
        sim = imf @ tf.T
        diag = sim.diag()
        acc_i2t = (sim.argmax(1) == torch.arange(len(names), device=sim.device)).float().mean().item()
        acc_t2i = (sim.argmax(0) == torch.arange(len(names), device=sim.device)).float().mean().item()
        off = (sim.sum() - diag.sum()) / (sim.numel() - len(names))
        print(f"  {tmpl!r:40s} i2t {acc_i2t:.2f} t2i {acc_t2i:.2f}  match cos {diag.mean():.3f}  "
              f"non-match {off:.3f}  margin {diag.mean()-off:.3f}")

if __name__ == "__main__":
    for m in sys.argv[1:]:
        main(m)
