# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
from pathlib import Path

# Make the package importable without installation (local builds);
# on Read the Docs the package is also pip-installed (see .readthedocs.yaml).
DOCS_SOURCE = Path(__file__).resolve().parent
REPO_ROOT = DOCS_SOURCE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import radcalnet_oc

# -- Project information -----------------------------------------------------

project = 'radcalnet_oc'
copyright = '2024-2026, Tristan Harmel'
author = 'Tristan Harmel'
version = radcalnet_oc.__version__
release = radcalnet_oc.__version__
today_fmt = '%Y-%m-%d'

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_copybutton',
    'sphinxcontrib.mermaid',
    'myst_nb',
]

templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# examples: working notebooks with local data paths, kept with the sources but not rendered
exclude_patterns = ['_build', '**.ipynb_checkpoints', 'Thumbs.db', '.DS_Store', 'tutorials/data/**']

# -- Autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
autoclass_content = 'both'          # the parameters are documented in __init__
autodoc_typehints = 'none'          # types are given in the docstrings
autodoc_member_order = 'bysource'
# 'members' is set in the autosummary templates (_templates/autosummary/) to
# avoid documenting objects twice
add_module_names = False

# The docstrings use reST fields (":param x:"); napoleon also converts the
# NumPy sections ("Parameters", "Notes") if any.
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_ivar = True
napoleon_preprocess_types = True

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'scipy': ('https://docs.scipy.org/doc/scipy', None),
    'xarray': ('https://docs.xarray.dev/en/stable', None),
    'pandas': ('https://pandas.pydata.org/docs', None),
    'matplotlib': ('https://matplotlib.org/stable', None),
    # glint uncertainty and flags of radcalnet_oc.coxmunk: coxmunk.uncertainty (coxmunk >= 1.9)
    'coxmunk': ('https://coxmunk.readthedocs.io/en/latest', None),
}

# short references of the coxmunk.uncertainty docstrings (re-exported in radcalnet_oc.coxmunk): resolved in the
# coxmunk documentation, not by intersphinx, which needs the full names
nitpick_ignore = [('py:data', 'GLINT_FLAGS'), ('py:func', 'glint_flags'), ('py:func', 'glint_uncertain')]

# labelled equations are numbered by page and cited with :eq:
math_eqref_format = '({number})'

# -- Options for HTML output -------------------------------------------------

html_theme = 'sphinx_book_theme'
pygments_style = 'sphinx'

html_theme_options = {
    'repository_url': 'https://github.com/Tristanovsk/radcalnet_oc',
    'repository_branch': 'main',
    'path_to_docs': 'docs/source',
    'use_repository_button': True,
    'use_issues_button': True,
    'use_edit_page_button': True,
    'use_download_button': True,
    'navigation_with_keys': True,
    'show_toc_level': 2,
    'logo': {
        'image_light': '_static/radcalnet-oc-logo.svg',
        'image_dark': '_static/radcalnet-oc-logo-dark.svg',
        'alt_text': 'radcalnet_oc - home',
    },
}

html_title = ''
# vector logos and favicon (docs/logo/make_logos.py); the PNG files are kept for the README
html_logo = '_static/radcalnet-oc-logo.svg'
html_favicon = '_static/radcalnet-oc-favicon.svg'

html_static_path = ['_static']
html_css_files = ['custom.css']
html_show_sourcelink = False
html_last_updated_fmt = today_fmt

htmlhelp_basename = 'radcalnet_oc_doc'

# -- MyST / notebook rendering -----------------------------------------------

myst_enable_extensions = [
    'amsmath',
    'colon_fence',
    'deflist',
    'dollarmath',
    'html_admonition',
    'html_image',
    'linkify',
    'smartquotes',
]
myst_heading_anchors = 3

# The tutorial notebooks need the look-up tables that are not available on
# Read the Docs: they are rendered with the outputs stored in the notebooks,
# not executed.
nb_execution_mode = 'off'
nb_merge_streams = True
suppress_warnings = ['mystnb.unknown_mime_type', 'myst.header']
