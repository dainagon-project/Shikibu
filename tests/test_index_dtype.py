"""特徴の番号を int32 で読む（学習器の既定）。変更禁止ではない。

- BatchLoader(index_dtype="int32") の番号・区切りは int32 で、int64 の版と同じ値。kings は int64 のまま
- BatchLoader の既定は従来どおり int64、知らない型は断る
- ネットワークの出力と勾配は、int32 と int64 で完全に同じ（torch の経路・疎な順伝播と勾配・Triton の解釈モード）
"""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import shikibu_feat  # noqa: E402
from m2_data import make_dataset  # noqa: E402
from shikibu import networks, train  # noqa: E402


@pytest.fixture(scope="module")
def psv(tmp_path_factory):
    d = tmp_path_factory.mktemp("idx")
    return make_dataset(d, n_files=1, per_file=600)[0][0]


@pytest.mark.parametrize("version", [0, 2, 12])
def test_int32_batches_equal_int64_batches(psv, version):
    a = shikibu_feat.BatchLoader([str(psv)], 256, version, seed=3, num_threads=2)
    b = shikibu_feat.BatchLoader([str(psv)], 256, version, seed=3, num_threads=2, index_dtype="int32")
    n = 0
    for x, y in zip(a, b):
        for k in ("stm_indices", "stm_offsets", "nstm_indices", "nstm_offsets"):
            assert x[k].dtype == np.int64 and y[k].dtype == np.int32, k
            assert np.array_equal(x[k], y[k].astype(np.int64)), k
        assert y["kings"].dtype == np.int64 and np.array_equal(x["kings"], y["kings"])
        assert np.array_equal(x["score"], y["score"]) and np.array_equal(x["result"], y["result"])
        n += 1
    assert n > 0


def test_unknown_index_dtype_is_refused(psv):
    with pytest.raises(ValueError, match="index_dtype"):
        shikibu_feat.BatchLoader([str(psv)], 256, 0, index_dtype="int16")


def test_trainer_reads_int32():
    assert train.INDEX_DTYPE == "int32"


def _batch(n_rows, seed):
    g = torch.Generator().manual_seed(seed)
    counts = torch.randint(1, 40, (24,), generator=g)
    offs = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)[:-1]])
    si = torch.randint(0, n_rows, (int(counts.sum()),), generator=g)
    ni = torch.randint(0, n_rows, (int(counts.sum()),), generator=g)
    kings = torch.randint(0, 81, (24, 2), generator=g)
    return si, offs, ni, offs.clone(), kings


def _run(model, args, dtype):
    si, so, ni, no, kings = args
    model.zero_grad(set_to_none=True)
    z = model(si.to(dtype), so.to(dtype), ni.to(dtype), no.to(dtype), kings=kings, base=True)
    z.sum().backward()
    g = model.ft.weight.grad
    return z.detach().clone(), (g.to_dense() if g.is_sparse else g).clone()


@pytest.mark.parametrize("name,sparse,kernel", [
    ("raypair0_32x2-8-8", False, "torch"),
    ("halfkp_32x2-8-8_f", False, "torch"),
    ("halfkp_32x2-8-8_f", True, "torch"),
    ("halfkp_32x2-8-8_f", False, "triton"),
])
def test_network_same_with_int32_and_int64(name, sparse, kernel):
    if kernel == "triton":
        pytest.importorskip("triton")
    torch.manual_seed(0)
    m = networks.build(name)
    m.FT_FORWARD_SPARSE = sparse
    m.FT_GRAD_SPARSE = sparse
    m.FT_KERNEL = kernel
    plane = networks._PLANE.get(m.FEATURE_VERSION)
    n_rows = plane[0] * plane[1] if plane else m.ft.weight.shape[0]  # 因数分解つきは本体の行だけを番号にする
    args = _batch(n_rows, 5)
    z64, g64 = _run(m, args, torch.int64)
    z32, g32 = _run(m, args, torch.int32)
    assert torch.equal(z64, z32)
    assert torch.equal(g64, g32)
