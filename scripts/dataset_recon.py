#!/usr/bin/env python3
"""Dataset reconnaissance executable script."""

import sys
from pathlib import Path

# Add src to path if running directly from repository root
repo_root = Path(__file__).resolve().parent.parent
src_dir = repo_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from vision_feature_lab.data.reconnaissance.runner import main

if __name__ == "__main__":
    main()
