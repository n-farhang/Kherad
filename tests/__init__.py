"""Marks the suite as a package so it can be run from anywhere.

Some tests drive the offline demo in ``examples/research_demo_review.py``, and
tests share helpers as ``tests.support.<module>``. The package itself is
installed (``pip install -e .``) and needs no path help, but the examples and
the helpers are repository files rather than library code, so the repository
root has to be importable.

With this file present, ``unittest discover -s tests`` walks up to the
directory above the package and puts *that* on ``sys.path`` -- which is the
repository root. The suite then runs from any working directory. Each folder
below has its own ``__init__.py`` for the same reason: discovery enters
packages only. ``README.md`` says what each folder holds.
"""
