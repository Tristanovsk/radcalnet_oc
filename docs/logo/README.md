# Logos

`python make_logos.py <outdir>` writes the SVG logos (light / dark) and favicons of radcalnet_oc and SOS-ABS,
with the text converted to outlines (Lato Bold / Black, SIL Open Font License), so that they render the same
without the font. The PNG files of `docs/source/_static` (used by the README) are exported from the SVG:
`inkscape <file>.svg --export-type=png --export-width=692`.
