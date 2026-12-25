#!/usr/bin/env python
"""Shikibu のデータ用コマンド（§S3.1・§S4）。中身は shikibu.data_tools にある。

  python tools/shk_tools.py stats DATA...
  python tools/shk_tools.py estimate-scale DATA... [--sample N] [--seed S]
  python tools/shk_tools.py shuffle DATA... --out DIR [--records-per-shard N] [--seed S] [--mem-limit-mb M]

同じことは python -m shikibu data … でもできる（docs/README の「すぐ始める」）。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from shikibu.data_tools import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
