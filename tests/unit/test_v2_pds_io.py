"""PDS3 (attached/detached label) and VICAR readers on synthetic files."""

import numpy as np

from velarya.bench.pds_io import read_pds_image


def _cube(nb=3, nl=6, ns=8):
    return (np.arange(nb * nl * ns) % 251).astype(np.uint8).reshape(nb, nl, ns)


def test_attached_pds3_label_bsq(tmp_path):
    c = _cube()
    rb = 8
    lab = (f"PDS_VERSION_ID = PDS3\nRECORD_BYTES = {rb}\n^IMAGE = 33\nOBJECT = IMAGE\n LINES = 6\n LINE_SAMPLES = 8\n"
           " BANDS = 3\n SAMPLE_BITS = 8\n BAND_STORAGE_TYPE = BAND_SEQUENTIAL\nEND_OBJECT = IMAGE\nEND\n")
    head = lab.encode().ljust(32 * rb, b" ")
    p = tmp_path / "a.IMG"
    p.write_bytes(head + c.tobytes())
    img, meta = read_pds_image(p)
    assert np.allclose(img, c.astype(np.float32).mean(0) / 255)
    assert meta["IMAGE.LINES"] == "6"


def test_detached_label_and_vicar(tmp_path):
    c = _cube()
    p = tmp_path / "b.IMG"
    p.write_bytes(c.transpose(1, 0, 2).tobytes())  # line-interleaved
    (tmp_path / "b.LBL").write_text('RECORD_BYTES = 8\n^IMAGE = ("b.IMG", 1)\nOBJECT = IMAGE\n LINES = 6\n'
                                    " LINE_SAMPLES = 8\n BANDS = 3\n BAND_STORAGE_TYPE = LINE_INTERLEAVED\nEND_OBJECT = IMAGE\nEND\n")
    img, _ = read_pds_image(p)
    assert np.allclose(img, c.astype(np.float32).mean(0) / 255)
    v = tmp_path / "c.IMG"
    hdr = "LBLSIZE=64 FORMAT='BYTE' ORG='BSQ' NL=6 NS=8 NB=3".ljust(64).encode()
    v.write_bytes(hdr + c.tobytes())
    img, _ = read_pds_image(v)
    assert np.allclose(img, c.astype(np.float32).mean(0) / 255)
