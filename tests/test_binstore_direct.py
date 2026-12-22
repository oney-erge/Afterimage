"""O_DIRECT reads (binstore.BinaryWeightReader) return the same bytes as buffered reads,
for blobs at unaligned offsets, of unaligned lengths and at the end of the file."""
import numpy as np
import pytest

from afterimage.runtime import binstore


def _store(path):
    rng = np.random.default_rng(0)
    blobs = [rng.integers(0, 255, n, dtype=np.uint8) for n in (17, 3 << 20, 5,
                                                              (1 << 20) + 4093, 2 << 20,
                                                              (37 << 20) + 123)]
    blobs[2] = rng.standard_normal(1000).astype(np.float32)
    blobs[-1] = rng.standard_normal((2049, 4099)).astype(np.float32)   # 33.6 MB, chunked
    blobs.append(rng.standard_normal((513, 1031)).astype(np.float32))   # last: ends unaligned
    with binstore.BinaryWeightWriter(path) as w:
        refs = [w.write(b) for b in blobs]
    return blobs, refs


def test_direct_reads_match_buffered(tmp_path, monkeypatch):
    path = tmp_path / "weights.bin"
    blobs, refs = _store(path)
    with binstore.BinaryWeightReader(path) as direct:
        if direct._dfd is None:
            pytest.skip("O_DIRECT is not available on this filesystem")
        monkeypatch.setenv("AFTERIMAGE_DIRECT_IO", "0")
        with binstore.BinaryWeightReader(path) as buffered:
            assert buffered._dfd is None
            for blob, ref in zip(blobs, refs):
                ref = ref.__dict__ if hasattr(ref, "__dict__") else ref
                a = direct.read(ref, verify=True)
                b = buffered.read(ref, verify=True)
                assert a.dtype == blob.dtype and a.shape == blob.shape
                assert np.array_equal(a, blob) and np.array_equal(b, blob)
                a[...] = 0                     # private, writable buffers
                assert np.array_equal(direct.read(ref), blob)


def test_direct_read_detects_corruption(tmp_path):
    path = tmp_path / "weights.bin"
    blobs, refs = _store(path)
    ref = dict(refs[1].__dict__)
    ref["crc32"] ^= 1
    with binstore.BinaryWeightReader(path) as r:
        with pytest.raises(ValueError, match="checksum mismatch"):
            r.read(ref, verify=True)
