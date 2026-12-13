#!/usr/bin/env python3
"""Same as `python -m cft diagnose`; run from the repo root with PYTHONPATH=src."""

import sys

from cft.diagnose import main

sys.exit(main())
