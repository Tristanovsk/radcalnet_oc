"""
RadCalNet WG meeting of 7 December 2026: deck built on the April 2026 deck (Magellium template, cherry-picked
slides 1, 2, 4, 5 and 30) with new slides in Times New Roman and the figures of make_figures.py.

    python build_deck.py [--force]

Refuses to overwrite a deck edited by hand since the last build (sha256 in .last_build.json) unless --force.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DIR = Path('/home/harmel/Gdrive/radcalnet/presentation/wg_20261207')
FIG = DIR / 'figures'
OLD = Path('/home/harmel/Gdrive/radcalnet/presentation/old')
TEMPLATE = OLD / 'Harmel_etal_radcalnet_meeting_20260407_newmodel.pptx'
OUTPUT = DIR / 'Harmel_etal_radcalnet_wg_20261207.pptx'
LATEX = REPO / 'reports/ESA_official/latex'
U = {'VEIT': LATEX / 'QA4EO-WGCV-RadCalNet-Venise-U-v1/media/v1.3',
     'GABU': LATEX / 'QA4EO-WGCV-RadCalNet-Galata-U-v1/media/v1.3',
     'CORO': LATEX / 'QA4EO-WGCV-RadCalNet-CORO-U-v1/media/v1.3'}
GRS = Path('/home/harmel/Dropbox/Dropbox/work/git/satellite_app/grs/report')

FONT = 'Times New Roman'
TEAL, INK, GREY, RED = RGBColor(0x0D, 0x55, 0x5C), RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x55, 0x5F, 0x62), \
    RGBColor(0xB0, 0x1E, 0x1E)
GREEN, CARD = RGBColor(0x1E, 0x7B, 0x34), RGBColor(0xEE, 0xF3, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DONE = RGBColor(0xCC, 0x00, 0x00)   # user edit (Google Slides, 7 Dec. 2026): 'done' in bold red
#: deck edited by the user in Google Slides (7 Dec. 2026, 17:07): source of the adjacency drawing of slide 25
USER_EDIT = HERE / 'assets/user_edit_20261207_1707.pptx'
#: same, 17:45: source of the slide 'adjacency above water' (S2 image at the Banana River site, added by the user)
USER_EDIT_1745 = HERE / 'assets/user_edit_20261207_1745.pptx'
KEEP = [1, 2, 4, 5, 30]          # slides of the April deck (1-based)

prs = Presentation(TEMPLATE)
LAYOUT = prs.slide_layouts.get_by_name('OBJECT')


# ------------------------------------------------------------------------------------------------------- helpers
def drop_slide(prs, slide):
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        if prs.slides.part.related_part(sldId.rId) is slide.part:
            prs.part.drop_rel(sldId.rId)
            sldIdLst.remove(sldId)
            return


def move_slide(prs, slide, index):
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        if prs.slides.part.related_part(sldId.rId) is slide.part:
            sldIdLst.remove(sldId)
            sldIdLst.insert(index, sldId)
            return


def set_title(slide, text, size=21):
    ph = [p for p in slide.placeholders if p.placeholder_format.idx == 0][0]
    tf = ph.text_frame
    tf.text = text
    for r in tf.paragraphs[0].runs:
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True


def new_slide(title):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)
    set_title(s, title)
    return s


def picture(slide, path, left, top, width, height, align='center'):
    """Picture fitted in the box (inches), aspect ratio kept."""
    w, h = Image.open(path).size
    scale = min(width / w, height / h)
    pw, ph = w * scale, h * scale
    x = left + (width - pw) / 2 if align == 'center' else left
    y = top + (height - ph) / 2
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))


def text(slide, left, top, width, height, lines, size=15, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bold_first=False):
    """lines: list of str or (str, dict(size, bold, color, bullet, italic))."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, line in enumerate(lines):
        txt, opt = (line, {}) if isinstance(line, str) else line
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(opt.get('space', 4))
        bullet = opt.get('bullet', False)
        r = p.add_run()
        r.text = ('•  ' if bullet is True else (bullet or '')) + txt
        f = r.font
        f.name, f.size = FONT, Pt(opt.get('size', size))
        f.bold = opt.get('bold', bold_first and i == 0)
        f.italic = opt.get('italic', False)
        f.color.rgb = opt.get('color', color)
    return tb


def card(slide, left, top, width, height, head, lines, size=14, head_size=15, color=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width),
                                 Inches(height))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = CARD
    box.line.color.rgb = color
    box.line.width = Pt(1.25)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = Inches(0.05)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = head
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(head_size), True, color
    for line in lines:
        p = tf.add_paragraph()
        p.space_before = Pt(2)
        for k, part in enumerate(('•  ' + line).split('**')):   # **...**: bold
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.name, r.font.size, r.font.color.rgb, r.font.bold = FONT, Pt(size), INK, k % 2 == 1
    return box


def copy_shapes(src_slide, dst_slide, keep):
    """Copy the shapes of src_slide for which keep(shape) is true (with their pictures) onto dst_slide."""
    from pptx.oxml.ns import qn
    for sh in src_slide.shapes:
        if not keep(sh):
            continue
        el = copy.deepcopy(sh._element)
        for node in el.iter():
            for attr in (qn('r:embed'), qn('r:link')):
                rid = node.get(attr)
                if rid:   # pictures: new image part of the destination package (no clash of media names)
                    import io
                    blob = src_slide.part.related_part(rid).blob
                    node.set(attr, dst_slide.part.get_or_add_image_part(io.BytesIO(blob))[1])
        dst_slide.shapes._spTree.append(el)


def caption(slide, left, top, width, txt, size=11):
    return text(slide, left, top, width, 0.3, [(txt, dict(size=size, italic=True, color=GREY))])


def section(title, subtitle, title_size=32, sub_size=18, title_box=(0.6, 1.7, 8.8, 1.2),
            sub_box=(0.6, 2.9, 8.8, 1.0)):
    '''Section slide; subtitle: one string or a list of lines.'''
    s = new_slide('')
    text(s, *title_box, [(title, dict(size=title_size, bold=True, color=TEAL))], align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    subs = [subtitle] if isinstance(subtitle, str) else subtitle
    text(s, *sub_box, [(t, dict(size=sub_size, color=GREY, italic=True)) for t in subs], align=PP_ALIGN.CENTER)
    return s


# ------------------------------------------------------------------------------------------ cherry-picked slides
old = list(prs.slides)
kept = {n: old[n - 1] for n in KEEP}
for n, s in enumerate(old, 1):
    if n not in KEEP:
        drop_slide(prs, s)

# title slide
s1 = kept[1]
for sh in s1.shapes:
    if not sh.has_text_frame:
        continue
    t = sh.text_frame.text
    if t.startswith('Inclusion'):
        ps = sh.text_frame.paragraphs
        ps[0].runs[0].text = 'RadCalNet-OC: model update, AERONET-OC water sites'
        ps[1].runs[0].text = 'and Sentinel-2 / Sentinel-3 results'
    elif t.startswith('MEETING'):
        r = sh.text_frame.paragraphs[0].runs[0]
        r.text, r.font.size = 'RadCalNet WG 2026-12-07', Pt(18)

# chain diagram (April slide 30): data distribution is now delivered
s30 = kept[30]
set_title(s30, 'From AERONET-OC to the RadCalNet-OC products')
for sh in s30.shapes:
    if sh.has_text_frame and sh.text_frame.text == 'perspective':
        sh.text_frame.paragraphs[0].runs[0].text = 'delivered'
        sh.text_frame.paragraphs[0].runs[0].font.color.rgb = GREEN
set_title(kept[4], 'TOA reflectance: radiative transfer equation')
set_title(kept[5], 'Terms of the TOA reflectance and their sources')
REMOVED_LINES = [(2.8, 2.62), (3.45, 2.58), (3.6, 2.58), (2.91, 2.62), (5.1, 2.58), (5.7, 2.62), (6.34, 2.59)]
MOVED_LINES = {(4.98, 4.07): 5.02, (6.75, 4.07): 6.89}
for sh in list(kept[5].shapes):
    xy = (round(sh.left / 914400, 2), round(sh.top / 914400, 2))
    if sh.shape_type == 9 and xy in REMOVED_LINES:
        sh._element.getparent().remove(sh._element)
    elif sh.shape_type == 9 and xy in MOVED_LINES:
        sh.left = Inches(MOVED_LINES[xy])
    elif sh.has_text_frame and sh.text_frame.text.startswith('gaseous absorption'):
        sh.left, sh.width = Inches(3.98), Inches(2.1)
        sh.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    elif sh.has_text_frame and sh.text_frame.text.startswith('sunglint'):
        sh.left = Inches(6.24)
    elif sh.has_text_frame and sh.text_frame.text == 'wind speed':
        sh.left = Inches(6.02)

# ------------------------------------------------------------------------------------------------- new slides
order = [kept[1], kept[2]]

# status of the April perspectives
s = new_slide('Since April 2026: status of the perspectives')
rows = [('generalisation to multiple sites', 'done: VEIT (Venise / AAOT), GABU (Galata), CORO (Section-7)', GREEN),
        ('addition of sunglint', 'done: direct glint, glint flags and glint uncertainty (v1.2)', GREEN),
        ('application to satellite missions', 'done: Sentinel-2 MSI (2017-2026) and Sentinel-3 OLCI A/B (2016-2026)',
         GREEN),
        ('uncertainty proxy / estimate', 'done: budget per measurement + model gap from the S2 matchups', GREEN),
        ('RadCalNet site documents', 'done: Q and U documents of the 3 sites (rev. 2, 4 Dec. 2026)', GREEN),
        ('temporal interpolation (30-min delivery)', 'daily files at 10 nm, per AERONET-OC measurement', GREY),
        ('HYPERNETS sites, fluorescence (FLEX)', 'open (invRrs has a fluorescence term)', GREY)]
y = 0.85
text(s, 0.4, y, 3.6, 0.4, [('April perspective', dict(size=16, bold=True, color=TEAL))])
text(s, 4.1, y, 5.6, 0.4, [('December status', dict(size=16, bold=True, color=TEAL))])
for a, b, c in rows:
    y += 0.58
    text(s, 0.17, y, 3.83, 0.55, [(a, dict(size=15, bold=True))])
    text(s, 4.1, y, 5.6, 0.55, [(b, dict(size=15, color=DONE if c == GREEN else c, bold=c == GREEN))])
order.append(s)

# what changed in the model
s = new_slide('radcalnet_oc 1.0 → 1.2 (Nov. 2026): what changed in the model')
card(s, 0.3, 0.8, 4.6, 2.2, 'Gaseous absorption', [
    'coupling with scattering: photon path-length model fitted on **SOS-ABS** (O2, H2O)',
    'O2-A and O2-B line by line (HITRAN) instead of REPTRAN',
    'saturated H2O cores (1380, 1880 nm) refitted'], size=16, head_size=17)
card(s, 5.1, 0.8, 4.6, 2.2, 'Atmosphere and surface', [
    'Rayleigh scaled with the surface pressure',
    '**log-log interpolation** of the LUT between wavelength nodes (< 0.1 % vs OSOAA)',
    'wind interpolation of the LUT; direct sunglint (Cox-Munk) and its flags'], size=16, head_size=17)
card(s, 0.3, 3.1, 4.6, 2.2, 'Water', [
    'hyperspectral Rrs from AERONET-OC (invRrs, 350-1150 nm, nadir)',
    '**Rrs extended to the SWIR** (pure water + bbp)',
    'provenance of the reconstruction recorded'], size=16, head_size=17)
card(s, 5.1, 3.1, 4.6, 2.2, 'Products and traceability', [
    '**uncertainty budget** (inputs + glint + model gap)',
    'RadCalNet-OC daily products at 10 nm, **glint-filtered** copy',
    'TSIS-1 (default) and Thuillier 2003 (S2 L1C E0); regression tests, verification kit'], size=16, head_size=17)
order.append(s)
order += [kept[4], kept[5]]

# examples
s = new_slide('Example 1: terms of the TOA reflectance')
picture(s, FIG / 'model_terms.png', 0.2, 0.8, 9.6, 3.9)
text(s, 0.4, 4.75, 9.2, 0.6, [('Water signal: < 15 % of the TOA in the blue, ~0 beyond 750 nm; sunglint matters in the '
                               'NIR-SWIR even off-specular', dict(size=15))])
order.append(s)

s = new_slide('Example 2: gaseous absorption coupled with scattering')
picture(s, FIG / 'model_gas_coupling.png', 0.2, 0.8, 9.6, 3.6)
text(s, 0.4, 4.45, 9.2, 0.9, [
    ('Decoupled transmittances (v1.0) make the absorption bands too deep: +4 to +63 % in O2-A, +17 to +31 % at '
     '822-900 nm, x2-3 at 940 nm', dict(size=15, bullet=True)),
    ('Path-length model: Tg = (1 + s² η τ)^(-1/s²), fitted on SOS-ABS: band error 4-57 % → 1-6 %',
     dict(size=15, bullet=True))])
order.append(s)

s = new_slide('Example 3: O2-A line by line and aerosol load')
picture(s, FIG / 'model_o2a.png', 0.1, 0.8, 4.9, 3.5)
picture(s, FIG / 'model_aot.png', 5.0, 0.8, 4.9, 3.5)
text(s, 0.3, 4.4, 9.4, 1.0, [
    ('REPTRAN O2-A is too deep at sub-nm resolution (equivalent width 4.42 vs 3.42 nm): HITRAN line by line',
     dict(size=15, bullet=True)),
    ('AOT(550) from 0.02 to 0.4: path reflectance x3-5 in the NIR-SWIR', dict(size=15, bullet=True))])
order.append(s)

s = new_slide('Example 4: direct sunglint and wind speed')
picture(s, FIG / 'model_sunglint_wind.png', 0.1, 0.8, 6.0, 4.5)
text(s, 6.2, 1.0, 3.6, 4.2, [
    ('Cox-Munk slope statistics, wind of the AERONET-OC station', dict(size=15, bullet=True)),
    ('Here VZA 30° on the glint side: glint ≫ path reflectance at all wavelengths', dict(size=15, bullet=True)),
    ('Glint uncertainty: ensemble of slope statistics, wind ± 1.5 m s⁻¹', dict(size=15, bullet=True)),
    ('→ glint flags and glint_uncertain band flag in the products', dict(size=15, bullet=True, bold=True))])
order.append(s)

s = new_slide('Example 5: water reflectance and its SWIR extension')
picture(s, FIG / 'model_water.png', 0.2, 0.8, 9.6, 3.6)
text(s, 0.4, 4.45, 9.2, 0.9, [
    ('Templates: clear, turbid and black water; Rrs beyond 1150 nm no longer set to zero', dict(size=15, bullet=True)),
    ('Pure-water absorption + particulate backscattering fitted on the NIR end: turbid Rrs(1240) ~ 1e-3 sr⁻¹',
     dict(size=15, bullet=True))])
order.append(s)

order.append(section('Application to AERONET-OC', 'three RadCalNet-OC water sites: VEIT, GABU, CORO',
                     title_size=36, sub_size=22, title_box=(0.6, 1.7, 8.8, 0.71), sub_box=(0.6, 2.9, 8.8, 0.47)))
order.append(s30)

s = new_slide('Three AERONET-OC platforms in RadCalNet (site questionnaires)')
# layout of the user (Google Slides, 7 Dec. 2026, 17:07): larger images in a zigzag, labels left-aligned,
# GABU label in white over its image
for img, box, code, lines, lbox, opt in [
        (FIG / 's2_veit_rgb.jpg', (0.13, 0.71, 4.63, 2.39), 'VEIT',
         ['Venise / AAOT tower, N Adriatic', '13 km off the coast', 'L2.0 2017-10 → 2025-07'],
         (0.13, 3.1, 3.1, 1.21), dict(size=13)),
        (FIG / 's2_gabu_rgb.jpg', (5.49, 0.78, 4.36, 2.25), 'GABU',
         ['Galata platform, Black Sea', 'off Varna, Bulgaria', 'ROI: 200 m minus platform'],
         (5.57, 0.78, 3.1, 1.16), dict(size=12, bold=True, color=WHITE)),
        (FIG / 's2_coro_rgb.jpg', (2.92, 3.19, 4.63, 2.39), 'CORO',
         ['Section-7 platform, Black Sea', 'off Constanta, Romania', 'L2.0 2019-08 → 2024-08'],
         (7.62, 4.37, 2.38, 1.21), dict(size=13))]:
    picture(s, img, *box)
    head = dict(size=17, bold=True, color=opt.get('color', TEAL))
    text(s, *lbox, [(code, head)] + [(l, opt) for l in lines], align=PP_ALIGN.LEFT)
order.append(s)

s = new_slide('Hyperspectral water reflectance from AERONET-OC (invRrs)')
picture(s, FIG / 'rrs_products_veit.png', 0.2, 0.8, 9.6, 3.5)
text(s, 0.4, 4.21, 9.2, 1.23, [
    ('VEIT: nadir Rrs of 22151 measurements (2017-2025): two-mode model fitted on the AERONET-OC bands',
     dict(size=16, bullet=True)),
    ('Leave-one-band-out: 620 nm overpredicted by 15 % (AAOT) and 27 % (Galata), ~0.8e-3 at TOA: '
     'a band-dependent budget term', dict(size=16, bullet=True))])
order.append(s)

s = new_slide('RadCalNet-OC products: TOA reflectance and sunglint flags')
picture(s, FIG / 'toa_envelope_veit.png', 0.1, 0.75, 5.9, 2.85)
picture(s, FIG / 'glint_nadir_veit.png', 6.0, 0.75, 3.9, 2.85)
text(s, 0.4, 3.63, 9.2, 1.29, [
    ('Daily files at 10 nm, nadir view, per AERONET-OC measurement, + a glint-filtered copy', dict(size=16, bullet=True)),
    ('glint_flags: none / low / moderate / high / near specular (glint fraction at 865 nm), '
     'glint_uncertain per band (> 5 % of TOA)', dict(size=16, bullet=True)),
    ('VEIT at nadir: direct sunglint in summer (May-Aug.), up to ~95 % of the times flagged', dict(size=16, bullet=True))])
order.append(s)

s = new_slide('Uncertainty budget of the simulated TOA reflectance')
picture(s, FIG / 'uncertainty_budget_veit.png', 0.61, 0.7, 8.52, 3.35)
text(s, 0.26, 4.01, 3.52, 1.39, [
    ('Inputs propagated through the model (central differences)', dict(size=14, bullet=True)),
    ('Blue: AOT (~1 %) and model gap', dict(size=14, bullet=True)),
    ('NIR-SWIR: sunglint model and model gap dominate', dict(size=14, bullet=True))])
text(s, 5.56, 4.04, 3.52, 1.34, [
    ('Model gap = part of the S2 matchup residual not explained by the budget, per glint level, SZA and band',
     dict(size=14, bullet=True)),
    ('865 nm: 1-2.2e-3 (no / low glint), 5-7e-3 (high)', dict(size=14, bullet=True))])
order.append(s)

s = new_slide('Combined uncertainty per sunglint level (U documents)')
picture(s, FIG / 'uncertainty_flags_sites.png', 0.25, 0.8, 9.5, 3.74)
text(s, 0.4, 4.54, 9.2, 0.97, [
    ('No / low glint: 1.5-2 % at 443 nm, 5-10 % at 865 nm; moderate glint doubles the NIR uncertainty',
     dict(size=16, bullet=True)),
    ('Use for calibration: discard moderate, high and near-specular glint; mask glint_uncertain bands',
     dict(size=16, bullet=True, bold=True))])
order.append(s)

order.append(section('Sentinel-2 and Sentinel-3 results',
                     ['from the site questionnaires (Q) and uncertainty reports (U)', 'revision 2', '4 December 2026'],
                     title_size=38, sub_size=24, title_box=(0.6, 1.71, 8.8, 0.74), sub_box=(0.6, 2.91, 8.8, 1.31)))

s = new_slide('Sentinel-2 MSI matchups: region of interest and glint flags')
picture(s, FIG / 'roi_sites.png', 0.1, 0.75, 4.5, 3.5)
picture(s, FIG / 'matchup_flags_veit.png', 4.65, 0.75, 5.25, 3.5)
text(s, 0.4, 4.3, 9.2, 0.97, [
    ('ROI: 400 m square (VEIT, GABU), 600 m (CORO), minus 100 m around the platform (median, outlier screen at 865 nm); S2 L1C 2017-2026, '
     'S2A/B/C, simulation at the scene geometry and MSI responses', dict(size=16, bullet=True)),
    ('Removing moderate glint (VEIT: 79 % of scenes kept) lowers the spread: 865 nm 12.1 → 10.1 %',
     dict(size=16, bullet=True))])
order.append(s)

s = new_slide('Sentinel-2 MSI: simulation against MSI at the three sites')
picture(s, FIG / 's2_bias_sites.png', 0.1, 0.8, 6.3, 4.4)
text(s, 6.45, 0.95, 3.4, 3.22, [
    ('Visible: within ±1.7 % (VEIT), -1.3 to +1.0 % (GABU), -1.7 to -1.0 % (CORO)', dict(size=16, bullet=True)),
    ('Red edge-NIR deficit common to the sites: 0.6-2.1e-3 (-4 to -9 %)', dict(size=16, bullet=True)),
    ('SWIR: dominated by the glint uncertainty', dict(size=16, bullet=True)),
    ('945 and 1375 nm not suitable over water', dict(size=16, bullet=True)),
    ('Median and IQR; with glint, glint_uncertain masked; grey band ±2 %', dict(size=14, italic=True, color=GREY))])
order.append(s)

s = new_slide('Sentinel-2 MSI per band at VEIT (258 scenes)')
picture(s, FIG / 's2_scatter_veit.png', 0.1, 0.75, 6.4, 4.6)
text(s, 6.55, 0.95, 3.3, 3.25, [
    ('Slopes ~1 in the visible, < 1 in the NIR-SWIR', dict(size=16, bullet=True)),
    ('Not the observation noise: scene-to-scene variability of real glint (station wind, mean slope statistics)',
     dict(size=16, bullet=True)),
    ('Check sensitivity to viewing geometry', dict(size=16, bullet=True)),
    ('Thin cirrus missing from the simulation (B10 excess)', dict(size=16, bullet=True)),
    ('Coloured by AOT(550)', dict(size=14, italic=True, color=GREY))])
order.append(s)

s = new_slide('Sentinel-3 OLCI: ratio OLCI / simulation (2016-2026)')
picture(s, FIG / 's3_ratio_sites.png', 0.1, 0.8, 9.8, 3.5)
text(s, 0.4, 4.35, 9.2, 1.0, [
    ('Blue: OLCI-B within ~1 % (r = 1.009-1.012 at 443 nm), OLCI-A +3 %, same at the three sites',
     dict(size=15, bullet=True)),
    ('NIR: r = 1.10-1.14 at 865 nm, 1.3 at 1020 nm, within u_sim (model gap); O2-A (Oa13) simulated too shallow',
     dict(size=15, bullet=True))])
order.append(s)

s = new_slide('Sentinel-3 OLCI: S3A − S3B and drift')
picture(s, FIG / 's3_a_minus_b.png', 0.1, 0.8, 5.8, 3.6)
text(s, 6.0, 0.95, 3.85, 4.3, [
    ('S3A − S3B = +1.2 to +2.5 % from 400 to 700 nm at all three sites: relative calibration of the two '
     'instruments, not the site', dict(size=14, bullet=True)),
    ('Drift (from 2019, month, VZA, SZA terms): S3A not significant; S3B +0.2 %/yr at 412-491 nm',
     dict(size=14, bullet=True)),
    ('S3A 2018 low at VEIT (open: not processing, not tandem)', dict(size=14, bullet=True))])
caption(s, 0.4, 4.45, 5.4, 'Error bars: 90 % bootstrap interval', size=12)
order.append(s)

# adjacency
s = new_slide('Last word: the adjacency model of GRS')
# drawing of the user (Sun, satellite, land and water, scattering), drawn in Google Slides on 7 Dec. 2026
copy_shapes(Presentation(USER_EDIT).slides[24], s,
            lambda sh: not sh.is_placeholder and not (sh.has_text_frame and sh.text_frame.text.startswith(
                ('Δρ_adj', 'Photon paths'))))
# equations of the adjacency model with the aerosol coupling (GRS adjacency paper), LaTeX: equations/adjacency.tex
picture(s, HERE / 'equations/adjacency.png', 5.3, 0.72, 4.6, 3.45)
text(s, 5.3, 4.25, 4.6, 1.2, [
    ('F: 6S environment function; land by SOS-ABS (three-albedo); ρ_e by fixed-point deconvolution',
     dict(size=13, bullet=True)),
    ('466 AERONET-OC matchups, 7 sites: neutral offshore; Río de la Plata AOT bias +0.059 → +0.012',
     dict(size=13, bullet=True))])
order.append(s)

# slide added by the user in Google Slides (7 Dec. 2026, 17:45): S2 example at the AERONET-OC Banana River site
s = new_slide('adjacency above water (S2 – aeronet-oc banana river site)')
copy_shapes(Presentation(USER_EDIT_1745).slides[25], s, lambda sh: not sh.is_placeholder)
order.append(s)

s = new_slide('Adjacency at the RadCalNet-OC sites (SMART-G + CAMS profiles)')
picture(s, FIG / 'adjacency_sites.png', 0.1, 0.8, 9.8, 3.5)
text(s, 0.4, 4.35, 9.2, 1.0, [
    ('865 nm, land 0.30: 0.3-0.4e-3 at VEIT at nadir, 0.4-0.7e-3 for the OLCI east views; 36-46 % of the AOT '
     'above 2 km', dict(size=14, bullet=True)),
    ('10-35 % of the VEIT NIR excess, not its common part (same excess 13-29 km from the coast): '
     'to be a budget term of the next RT model', dict(size=14, bullet=True))])
order.append(s)

# card sizes of the user (Google Slides, 7 Dec. 2026, 17:45)
s = new_slide('Key messages')
card(s, 0.3, 0.8, 4.6, 2.35, 'Model', [
    'radcalnet_oc 1.2: coupled gas absorption, O2 line by line, sunglint + flags, SWIR Rrs, uncertainty budget',
    'open source, documented, verification kit'], size=18, head_size=19)
card(s, 5.1, 0.8, 4.6, 2.35, 'AERONET-OC → RadCalNet', [
    '3 water sites: VEIT, GABU, CORO',
    'daily products at 10 nm with flags and uncertainty',
    'Q and U documents, revision 2'], size=18, head_size=19)
card(s, 0.3, 3.25, 4.6, 2.1, 'Sentinel-2 / Sentinel-3', [
    'visible: within ±2 % (MSI) and ~1 % (OLCI-B)',
    'S3A − S3B ≈ +2 % at all sites',
    'common NIR deficit ~1-2e-3'], size=18, head_size=19)
card(s, 5.1, 3.25, 4.6, 2.1, 'Next', [
    'NIR excess: aerosol backscatter, adjacency, cirrus',
    'next RT model with adjacency (task 33)',
    'HYPERNETS sites, O2-A (EnMAP / PRISMA)'], size=18, head_size=19)
order.append(s)

for i, sl in enumerate(order):
    move_slide(prs, sl, i)


# --------------------------------------------------------------------------------------------------------- write
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


rec = HERE / '.last_build.json'
last = json.loads(rec.read_text()) if rec.exists() else {}
if OUTPUT.exists() and '--force' not in sys.argv and last.get(str(OUTPUT)) != sha(OUTPUT):
    sys.exit(f'{OUTPUT} changed since the last build (edited by hand?): port the edits, then use --force')
prs.save(OUTPUT)
last[str(OUTPUT)] = sha(OUTPUT)
rec.write_text(json.dumps(last, indent=1))
print('written', OUTPUT, len(prs.slides), 'slides')
