"""RayPair の特徴の並べ替え（部分ごとに昇順にして順に書く）が、参照実装と同じ結果になる。変更禁止ではない。

全体を並べ替えていたのを、A1・A2・B1・B2 の部分ごとの並べ替えに変えた（速さのため）。
桂が多い局面（B2 が多い）・駒の多い局面・持ち駒の多い局面で、参照実装（reference/raypair_ref.py）と照合する。
"""
import pytest

import raypair_ref as ref

SFENS = [
    # 両者の桂が 2 枚ずつ、桂の利き先に駒が多い（B2）
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "4k4/9/2n1n4/1P1P1P3/9/3p1p1p1/4N1N2/9/4K4 b - 1",
    "k8/9/1nnn5/pPpPp4/9/4PpPpP/5NNN1/9/8K w N 1",
    # 持ち駒が多い
    "4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP2rb3g3s3n3l17p 1",
    # 成駒・大駒が並ぶ
    "+R+B+S+N+L+P2k/9/9/9/9/9/9/9/K+r+b+s+n+l+p2 b 2GP2g15p 1",
]


@pytest.mark.parametrize("v", [0, 1, 12, 13])
def test_feature_order_matches_reference(feat, v):
    for s in SFENS:
        for p in (0, 1):
            got = list(feat.extract_sfen(s, p, v))
            assert got == sorted(got), f"昇順でない: {s} p={p} v={v}"
            if v in (0, 1):
                assert got == ref.features(s, p, v), f"不一致: {s} p={p} v={v}"
