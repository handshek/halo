"""Hand-written SVG test fixtures, one per renderer feature. Test-only: never training or eval data."""

H = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 512 512">'
E = "</svg>"


def _s(body, head=H):
    return head + body + E


FIXTURES = {
    "rect_basic": _s('<rect width="512" height="512" fill="#f4ecd8"/>'
                     '<rect x="60" y="80" width="200" height="140" fill="steelblue"/>'
                     '<rect x="220" y="200" width="220" height="220" fill="#c33" fill-opacity="0.5"/>'),
    "rect_rounded": _s('<rect x="40" y="40" width="200" height="120" rx="30" fill="teal"/>'
                       '<rect x="280" y="40" width="190" height="300" rx="20" ry="80" fill="orange"/>'
                       '<rect x="40" y="220" width="200" height="200" ry="200" fill="purple" stroke="black" stroke-width="6"/>'),
    "circle_ellipse": _s('<circle cx="150" cy="150" r="100" fill="gold"/>'
                         '<ellipse cx="340" cy="330" rx="140" ry="70" fill="rgb(40,120,200)"/>'
                         '<circle cx="256" cy="256" r="60" fill="none" stroke="#333" stroke-width="12"/>'),
    "lines_caps": _s('<line x1="60" y1="80" x2="450" y2="80" stroke="black" stroke-width="30" stroke-linecap="butt"/>'
                     '<line x1="60" y1="200" x2="450" y2="200" stroke="crimson" stroke-width="30" stroke-linecap="round"/>'
                     '<line x1="60" y1="320" x2="450" y2="320" stroke="navy" stroke-width="30" stroke-linecap="square"/>'
                     '<line x1="100" y1="420" x2="400" y2="480" stroke="green" stroke-width="3"/>'),
    "polyline_joins": _s('<polyline points="40,200 140,60 240,200" fill="none" stroke="#a33" stroke-width="28" stroke-linejoin="miter"/>'
                         '<polyline points="270,200 370,60 470,200" fill="none" stroke="#3a3" stroke-width="28" stroke-linejoin="round"/>'
                         '<polyline points="40,450 140,310 240,450" fill="none" stroke="#33a" stroke-width="28" stroke-linejoin="bevel"/>'
                         '<polyline points="270,450 370,310 470,450" fill="#fc8" stroke="#333" stroke-width="4"/>'),
    "polygon_star_rules": _s('<polygon points="128,20 160,230 20,100 236,100 96,230" fill="tomato" fill-rule="nonzero"/>'
                             '<polygon points="384,20 416,230 276,100 492,100 352,230" fill="tomato" fill-rule="evenodd"/>'
                             '<polygon points="60,300 200,300 200,480 60,480" fill="none" stroke="black" stroke-width="10"/>'),
    "path_lines_abs_rel": _s('<path d="M 50 50 L 200 50 L 200 200 H 50 Z" fill="#69c"/>'
                             '<path d="m260 50 l150 0 l0 150 h-150 z" fill="#c96"/>'
                             '<path d="M50 260 V 460 H 250 V 260 Z M 100 310 h 100 v 100 h -100 z" fill="#6c9" fill-rule="evenodd"/>'
                             '<path d="M300 260 300 460 460 460z" fill="#96c"/>'),
    "path_cubic_smooth": _s('<path d="M40 300 C 40 100, 200 100, 200 300 S 360 500, 360 300 S 480 100 480 300" fill="none" stroke="#235" stroke-width="10"/>'
                            '<path d="M60 480 c 50 -80 150 -80 200 0 s 150 80 200 0 z" fill="#e9b" fill-opacity="0.8"/>'),
    "path_quad_smooth": _s('<path d="M30 250 Q 130 50 230 250 T 430 250 T 500 300" fill="none" stroke="darkorange" stroke-width="12"/>'
                           '<path d="M30 450 q 100 -150 200 0 t 200 0 Z" fill="olive"/>'),
    "path_arcs": _s('<path d="M80 230 A 45 45 0 0 1 125 185 L 125 230 Z" fill="red"/>'
                    '<path d="M230 230 A 45 45 0 1 1 275 275 L 275 230 Z" fill="green"/>'
                    '<path d="M300 100 a60 30 30 1 0 120 40" fill="none" stroke="blue" stroke-width="8"/>'
                    '<path d="M60 400 a80 50 0 0 0 160 0 a80 50 0 0 0 -160 0" fill="#ddd" stroke="#333" stroke-width="4"/>'
                    '<path d="M300 420a50 50 0 1 1 100 0" fill="none" stroke="purple" stroke-width="10"/>'),
    "path_compact_syntax": _s('<path d="M10,10l50.5.5.5,50-50.5-.5z" fill="black"/>'
                              '<path d="M100 100a25 25 0 1150 0" fill="none" stroke="red" stroke-width="6"/>'
                              '<path d="M200,200c10-40,60-40,70,0s60,40,70,0" fill="none" stroke="blue" stroke-width="6"/>'
                              '<path d="M50 400 L 200 300 1e2 450" fill="none" stroke="green" stroke-width="6"/>'),
    "path_nonzero_vs_evenodd": _s('<path d="M60 60 h200 v200 h-200 z M110 110 h100 v100 h-100 z" fill="navy"/>'
                                  '<path d="M290 60 h200 v200 h-200 z M340 110 v100 h100 v-100 z" fill="navy"/>'
                                  '<path d="M60 290 h200 v200 h-200 z M110 340 h100 v100 h-100 z" fill="navy" fill-rule="evenodd"/>'
                                  '<path d="M290 290 h200 v200 h-200 z M340 340 h100 v100 h-100 z" fill="navy" style="fill-rule:evenodd"/>'),
    "transforms": _s('<rect x="0" y="0" width="100" height="60" fill="#c33" transform="translate(50 40)"/>'
                     '<rect x="0" y="0" width="100" height="60" fill="#3c3" transform="translate(300,60) rotate(30)"/>'
                     '<rect x="-50" y="-30" width="100" height="60" fill="#33c" transform="rotate(-20 256 256) translate(256 256) scale(1.5 0.8)"/>'
                     '<rect x="0" y="0" width="100" height="60" fill="#cc3" transform="translate(60 380) skewX(30)"/>'
                     '<rect x="0" y="0" width="100" height="60" fill="#3cc" transform="translate(330 360) skewY(20)"/>'
                     '<circle cx="0" cy="0" r="30" fill="#c3c" transform="matrix(1.2 0.3 -0.2 0.9 420 460)"/>'),
    "nested_groups": _s('<g transform="translate(256 256)" fill="teal" stroke="black" stroke-width="3">'
                        '<g transform="rotate(45)"><rect x="-150" y="-20" width="300" height="40"/>'
                        '<g fill="coral" transform="scale(0.5)"><circle r="80"/><circle cx="200" r="40" stroke="none"/></g></g>'
                        '<g transform="rotate(-45)" fill="gold"><rect x="-150" y="-20" width="300" height="40"/></g></g>'),
    "group_opacity": _s('<rect width="512" height="512" fill="#fff8e7"/>'
                        '<g opacity="0.5"><circle cx="200" cy="220" r="120" fill="red"/><circle cx="310" cy="220" r="120" fill="blue"/></g>'
                        '<circle cx="256" cy="380" r="90" fill="green" stroke="black" stroke-width="30" opacity="0.5"/>'),
    "style_attr": _s('<rect x="40" y="40" width="200" height="200" style="fill:#2a9d8f; stroke:#264653; stroke-width:10"/>'
                     '<circle cx="360" cy="140" r="90" fill="red" style="fill: rgb(233,196,106) ;fill-opacity:0.7"/>'
                     '<g style="fill:#e76f51;opacity:0.8"><ellipse cx="256" cy="380" rx="200" ry="80"/></g>'),
    "colors": _s('<rect x="0" y="0" width="128" height="256" fill="cornflowerblue"/>'
                 '<rect x="128" y="0" width="128" height="256" fill="#abc"/>'
                 '<rect x="256" y="0" width="128" height="256" fill="rgb(10%, 60%, 30%)"/>'
                 '<rect x="384" y="0" width="128" height="256" fill="hsl(280, 60%, 50%)"/>'
                 '<g color="darkred"><rect x="0" y="256" width="256" height="256" fill="currentColor"/></g>'
                 '<rect x="256" y="256" width="256" height="256" fill="rgba(0,0,255,0.4)"/>'),
    "opacities": _s('<rect width="512" height="512" fill="#ffeedd"/>'
                    '<rect x="50" y="50" width="300" height="300" fill="blue" stroke="red" stroke-width="40" fill-opacity="0.3" stroke-opacity="0.6"/>'
                    '<rect x="160" y="160" width="300" height="300" fill="green" stroke="black" stroke-width="40" opacity="0.4"/>'),
    "linear_gradient": _s('<defs><linearGradient id="g1"><stop offset="0" stop-color="#ff0"/><stop offset="1" stop-color="#f00"/></linearGradient>'
                          '<linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="skyblue"/>'
                          '<stop offset="60%" stop-color="white" stop-opacity="0.5"/><stop offset="100%" style="stop-color:#336"/></linearGradient></defs>'
                          '<rect x="20" y="20" width="472" height="200" fill="url(#g1)"/>'
                          '<ellipse cx="256" cy="370" rx="230" ry="120" fill="url(#g2)"/>'),
    "linear_gradient_userspace_transform": _s(
        '<defs><linearGradient id="u" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="512" y2="512">'
        '<stop offset="0" stop-color="#0a3"/><stop offset="0.5" stop-color="#fe8"/><stop offset="1" stop-color="#a03"/></linearGradient>'
        '<linearGradient id="t" gradientTransform="rotate(90 0.5 0.5)"><stop offset="0" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>'
        '<linearGradient id="r" spreadMethod="reflect" x2="0.25"><stop offset="0" stop-color="#00f"/><stop offset="1" stop-color="#0ff"/></linearGradient></defs>'
        '<rect width="512" height="250" fill="url(#u)"/><circle cx="130" cy="380" r="110" fill="url(#t)"/>'
        '<rect x="270" y="280" width="220" height="200" fill="url(#r)"/>'),
    "radial_gradient": _s('<defs><radialGradient id="r1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#e63946"/></radialGradient>'
                          '<radialGradient id="r2" cx="0.3" cy="0.3" r="0.7" fx="0.25" fy="0.25"><stop offset="0" stop-color="#ffd"/>'
                          '<stop offset="0.7" stop-color="#48c"/><stop offset="1" stop-color="#024" stop-opacity="0.6"/></radialGradient>'
                          '<radialGradient id="r3" gradientUnits="userSpaceOnUse" cx="400" cy="400" r="100"><stop offset="0" stop-color="#fa0"/><stop offset="1" stop-color="#fa0" stop-opacity="0"/></radialGradient></defs>'
                          '<rect x="20" y="20" width="220" height="220" fill="url(#r1)"/>'
                          '<circle cx="380" cy="130" r="110" fill="url(#r2)"/>'
                          '<rect x="0" y="260" width="512" height="252" fill="url(#r3)"/>'),
    "gradient_href": _s('<defs><linearGradient id="base"><stop offset="0" stop-color="#2b9348"/><stop offset="1" stop-color="#eeef20"/></linearGradient>'
                        '<linearGradient id="vert" xlink:href="#base" x2="0" y2="1"/>'
                        '<radialGradient id="rad" href="#base"/></defs>'
                        '<rect x="20" y="20" width="220" height="470" fill="url(#vert)"/>'
                        '<circle cx="370" cy="256" r="130" fill="url(#rad)" stroke="url(#base)" stroke-width="16"/>'),
    "blur_filter": _s('<defs><filter id="b"><feGaussianBlur stdDeviation="8"/></filter>'
                      '<filter id="b2" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur in="SourceGraphic" stdDeviation="20"/></filter>'
                      '<filter id="b3"><feGaussianBlur stdDeviation="1.2"/></filter></defs>'
                      '<rect width="512" height="512" fill="#f6efe0"/>'
                      '<circle cx="140" cy="140" r="90" fill="#3a86ff" filter="url(#b)"/>'
                      '<ellipse cx="360" cy="160" rx="110" ry="70" fill="#ff006e" fill-opacity="0.7" filter="url(#b2)"/>'
                      '<rect x="80" y="300" width="160" height="160" fill="#2a2" filter="url(#b3)"/>'),
    "group_filter": _s('<defs><filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="6"/></filter></defs>'
                       '<rect width="512" height="512" fill="#fdf6e3"/>'
                       '<g filter="url(#soft)" opacity="0.8"><path d="M100 400 C 150 200, 350 200, 400 400 Z" fill="#6a994e"/>'
                       '<circle cx="250" cy="200" r="70" fill="#bc4749"/></g>'
                       '<g transform="translate(380 100) scale(2)" filter="url(#soft)"><circle r="25" fill="#386641"/></g>'),
    "watercolor_scene": _s('<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9ecae1"/><stop offset="1" stop-color="#fdf3e1"/></linearGradient>'
                           '<radialGradient id="sun"><stop offset="0" stop-color="#ffdd88"/><stop offset="1" stop-color="#ffaa55" stop-opacity="0"/></radialGradient>'
                           '<filter id="wash"><feGaussianBlur stdDeviation="3"/></filter></defs>'
                           '<rect width="512" height="512" fill="#f8f1e3"/><rect width="512" height="320" fill="url(#sky)" opacity="0.8"/>'
                           '<circle cx="380" cy="110" r="80" fill="url(#sun)"/>'
                           '<g filter="url(#wash)" fill-opacity="0.55"><path d="M0 330 Q 120 240 250 310 T 512 290 V 512 H 0 Z" fill="#7a9e7e"/>'
                           '<path d="M0 380 C 100 340 200 400 300 360 S 450 350 512 380 V 512 H 0 Z" fill="#4f772d"/></g>'
                           '<g stroke="#5b3a29" stroke-linecap="round" fill="none" stroke-opacity="0.8"><path d="M120 420 q 5 -60 -4 -120" stroke-width="7"/>'
                           '<path d="M118 340 l -30 -30 M 117 360 l 30 -35" stroke-width="3"/></g>'
                           '<ellipse cx="116" cy="280" rx="45" ry="38" fill="#2d6a4f" fill-opacity="0.6" filter="url(#wash)"/>'),
    "viewbox_scaled": _s('<rect x="0" y="0" width="100" height="100" fill="#eee"/><circle cx="50" cy="50" r="40" fill="#c0392b"/>'
                         '<path d="M10 90 L50 10 L90 90 Z" fill="none" stroke="#2c3e50" stroke-width="2"/>',
                         head='<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 100 100">'),
    "unsupported_mixed": _s('<rect width="512" height="512" fill="#fafafa"/><text x="20" y="40">hello</text>'
                            '<image href="x.png" x="0" y="0" width="10" height="10"/><circle cx="256" cy="256" r="100" fill="#09c"/>'
                            '<use href="#c"/>'),
}
