"""Text as SVG outlines (fontTools), so that the logos render identically without the font installed."""
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

LATO_BOLD = '/usr/share/fonts/truetype/lato/Lato-Bold.ttf'
LATO_BLACK = '/usr/share/fonts/truetype/lato/Lato-Black.ttf'
LATO_REGULAR = '/usr/share/fonts/truetype/lato/Lato-Regular.ttf'
_FONTS = {}


def font(path):
    if path not in _FONTS:
        f = TTFont(path)
        _FONTS[path] = (f, f.getGlyphSet(), f.getBestCmap(), f['head'].unitsPerEm, f['hmtx'])
    return _FONTS[path]


def width(text, path, size, tracking=0.):
    f, gs, cmap, upm, hmtx = font(path)
    s = size / upm
    w = sum(hmtx[cmap[ord(c)]][0] * s for c in text)
    return w + tracking * (len(text) - 1)


def glyphs(text, path, size, x, y, tracking=0.):
    """[(char, d, x_start, x_end)] of the glyph outlines, baseline at y."""
    f, gs, cmap, upm, hmtx = font(path)
    s = size / upm
    out = []
    for c in text:
        g = cmap[ord(c)]
        pen = SVGPathPen(gs)
        gs[g].draw(TransformPen(pen, (s, 0, 0, -s, x, y)))
        adv = hmtx[g][0] * s
        out.append((c, pen.getCommands(), x, x + adv))
        x += adv + tracking
    return out


def ink_bounds(text, path, size):
    """Horizontal ink extent (x_min of the first glyph, x_max of the last) relative to the pen origin."""
    f, gs, cmap, upm, hmtx = font(path)
    s = size / upm
    glyf = f['glyf'] if 'glyf' in f else None
    first, last = cmap[ord(text[0])], cmap[ord(text[-1])]
    xmin = glyf[first].xMin * s
    xmax = width(text[:-1], path, size) + glyf[last].xMax * s
    return xmin, xmax
