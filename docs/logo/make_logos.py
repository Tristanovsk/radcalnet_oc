"""SVG logos (light / dark) and favicons of radcalnet_oc and SOS-ABS, text as outlines (Lato)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgtext import LATO_BLACK, LATO_BOLD, LATO_REGULAR, glyphs, ink_bounds, width  # noqa: E402

BLUE = '#36a9e1'
THEMES = {
    'light': dict(grey='#8a8a8a', line='#555555', node='#ffffff', node_stroke='#555555', ink='#1f3b57',
                  sub='#6b7785'),
    'dark': dict(grey='#c9c9c9', line='#c9c9c9', node='#ffffff', node_stroke='#3a3a3a', ink='#e8eef4',
                 sub='#aab4bf'),
}


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h:.1f}" width="{w:.0f}" height="{h:.0f}" '
            f'role="img" aria-label="{title}">\n<title>{title}</title>\n{body}\n</svg>\n')


def paths(gl, colour):
    return '\n'.join(f'<path d="{d}" fill="{colour(c, i)}"/>' for i, (c, d, *_) in enumerate(gl))


# ---------------------------------------------------------------------------
# radcalnet_oc: network globe (three calibration sites) + RadCalNet / OC
# ---------------------------------------------------------------------------
def rcn_mark(t, cx=60., cy=62., r=46., stroke=1.0):
    nodes = [(cx - 38, cy - 37), (cx + 30, cy - 22), (cx - 18, cy + 18)]
    s = 15. * stroke ** 0.3
    lines = ''.join(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>'
                    for a, b in ((nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])))
    squares = ''.join(f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" rx="1.5"/>'
                      for x, y in nodes)
    return f'''<g>
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{BLUE}"/>
  <g fill="none" stroke="#ffffff" stroke-opacity="0.55" stroke-width="{1.6 * stroke:.2f}">
    <ellipse cx="{cx}" cy="{cy}" rx="{r * 0.42:.1f}" ry="{r:.1f}"/>
    <ellipse cx="{cx}" cy="{cy}" rx="{r:.1f}" ry="{r * 0.36:.1f}"/>
  </g>
  <ellipse cx="{cx}" cy="{cy}" rx="{r * 1.22:.1f}" ry="{r * 0.5:.1f}" transform="rotate(-28 {cx} {cy})"
           fill="none" stroke="{t['line']}" stroke-width="{1.4 * stroke:.2f}"/>
  <g stroke="{t['line']}" stroke-width="{2.2 * stroke:.2f}" stroke-linecap="round">{lines}</g>
  <g fill="{t['node']}" stroke="{t['node_stroke']}" stroke-width="{2.4 * stroke:.2f}">{squares}</g>
</g>'''


def radcalnet_logo(theme):
    t = THEMES[theme]
    size, x0, y1, y2 = 50., 128., 62., 116.
    top = glyphs('RadCalNet', LATO_BOLD, size, x0, y1)
    caps = {0, 3, 6}
    body = paths(top, lambda c, i: BLUE if i in caps else t['grey'])
    # OC: under Net, ink from the left of N to the right of t (justified by tracking)
    left = top[6][2] + ink_bounds('N', LATO_BOLD, size)[0]
    right = top[-1][2] + ink_bounds('t', LATO_BOLD, size)[1]
    xi = ink_bounds('OC', LATO_BOLD, size)
    tracking = (right - left) - (xi[1] - xi[0])
    oc = glyphs('OC', LATO_BOLD, size, left - xi[0], y2, tracking=tracking)
    body += '\n' + paths(oc, lambda c, i: BLUE)
    w = right + 6
    return svg(w, 128, rcn_mark(t) + '\n' + body, 'RadCalNet-OC')


def radcalnet_favicon():
    return svg(128, 128, rcn_mark(THEMES['light'], cx=64, cy=64, r=50, stroke=1.6), 'RadCalNet-OC')


# ---------------------------------------------------------------------------
# SOS-ABS: plane-parallel layers, a solar ray scattered in successive orders
# ---------------------------------------------------------------------------
LAYERS = ['#e3f3fc', '#bfe4f7', '#8fcff0', '#5bb8e8', BLUE, '#1d5f8c']
SUN = '#f5a623'


def sos_mark(t, cx=62., cy=62., r=48., stroke=1.0):
    n = len(LAYERS)
    h = 2 * r / n
    bands = ''.join(f'<rect x="{cx - r:.1f}" y="{cy - r + i * h:.1f}" width="{2 * r:.1f}" height="{h + 0.5:.1f}" '
                    f'fill="{c}"/>' for i, c in enumerate(LAYERS))
    # ray: in from the upper left, three scattering points (successive orders), out to the upper right
    rel = [(-0.92, -0.92), (-0.42, 0.02), (0.18, 0.38), (-0.02, -0.28), (0.46, -0.02), (0.98, -0.98)]
    p = [(cx + r * a, cy + r * b) for a, b in rel]
    d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in p)
    dots = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3.8 * stroke ** 0.5:.1f}"/>' for x, y in p[1:-1])
    ax, ay = p[-1]
    bx, by = p[-2]
    import math
    a = math.atan2(ay - by, ax - bx)
    L = 11 * stroke ** 0.5
    head = [(ax, ay), (ax - L * math.cos(a - 0.45), ay - L * math.sin(a - 0.45)),
            (ax - L * math.cos(a + 0.45), ay - L * math.sin(a + 0.45))]
    head_d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in head) + 'Z'
    return f'''<g>
  <defs><clipPath id="sos-disc"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath></defs>
  <g clip-path="url(#sos-disc)">{bands}</g>
  <circle cx="{cx - r * 0.95:.1f}" cy="{cy - r * 0.95:.1f}" r="{9 * stroke ** 0.5:.1f}" fill="{SUN}"/>
  <path d="{d}" fill="none" stroke="{SUN}" stroke-width="{3.0 * stroke:.2f}" stroke-linejoin="round" stroke-linecap="round"/>
  <path d="{head_d}" fill="{SUN}"/>
  <g fill="#ffffff" stroke="{SUN}" stroke-width="{2.2 * stroke:.2f}">{dots}</g>
</g>'''


def sos_logo(theme, subtitle=True):
    t = THEMES[theme]
    size, x0, y1 = 54., 132., 74.
    sos = glyphs('SOS', LATO_BLACK, size, x0, y1)
    x = sos[-1][3]
    abs_ = glyphs('-ABS', LATO_BLACK, size, x, y1)
    body = paths(sos, lambda c, i: t['ink']) + '\n' + paths(abs_, lambda c, i: BLUE)
    if not subtitle:   # compact variant (documentation sidebar)
        return svg(abs_[-1][3] + 6, 124, sos_mark(t) + '\n' + body, 'SOS-ABS')
    sub_size = 13.2
    sub = glyphs('SUCCESSIVE ORDERS · GASEOUS ABSORPTION', LATO_BOLD, sub_size, x0 + 2, 100., tracking=1.15)
    body += '\n' + paths(sub, lambda c, i: t['sub'])
    w = max(abs_[-1][3], sub[-1][3]) + 6
    return svg(w, 124, sos_mark(t) + '\n' + body, 'SOS-ABS')


def sos_favicon():
    return svg(128, 128, sos_mark(THEMES['light'], cx=64, cy=64, r=54, stroke=1.6), 'SOS-ABS')


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    files = {'radcalnet-oc-logo.svg': radcalnet_logo('light'), 'radcalnet-oc-logo-dark.svg': radcalnet_logo('dark'),
             'radcalnet-oc-favicon.svg': radcalnet_favicon(),
             'sos-abs-logo.svg': sos_logo('light'), 'sos-abs-logo-dark.svg': sos_logo('dark'),
             'sos-abs-logo-compact.svg': sos_logo('light', False),
             'sos-abs-logo-compact-dark.svg': sos_logo('dark', False),
             'sos-abs-favicon.svg': sos_favicon()}
    for k, v in files.items():
        open(os.path.join(out, k), 'w').write(v)
        print(k, len(v))
