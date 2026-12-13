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


def test_pointer_ignores_digits_in_filename(tmp_path):
    from velarya.bench.pds_io import _pointer_record

    assert _pointer_record('("0000MD0000000000100026C00_DRCX.IMG")') == (1, False)
    assert _pointer_record('("X12.IMG", 7)') == (7, False)
    assert _pointer_record("11") == (11, False)
    assert _pointer_record('("A.IMG", 513 <BYTES>)') == (513, True)


def test_cahv_roundtrip():
    from velarya.bench.pds_io import read_cahv
    from velarya.geometry.camera import PinholeCamera
    from velarya.geometry.se3 import exp_so3

    R = exp_so3(np.array([0.1, -0.3, 0.7]))  # camera axes in the reference frame
    cam = PinholeCamera(1300.0, 1302.0, 1050.5, 760.25, 2108, 1533)
    C = np.array([1.0, 2.0, -3.0])
    A = R[:, 2]
    H = cam.fx * R[:, 0] + cam.cx * A
    V = cam.fy * R[:, 1] + cam.cy * A
    f = lambda v: ", ".join(f"{x:.9e}" for x in v)  # noqa: E731
    lab = (f"GROUP = GEOMETRIC_CAMERA_MODEL_PARMS\n MODEL_TYPE = CAHV\n MODEL_COMPONENT_1 = ({f(C)})\n"
           f" MODEL_COMPONENT_2 = ({f(A)})\n MODEL_COMPONENT_3 = ({f(H)})\n MODEL_COMPONENT_4 = ({f(V)})\n"
           " REFERENCE_COORD_SYSTEM_NAME = ROVER_NAV_FRAME\nEND_GROUP = GEOMETRIC_CAMERA_MODEL_PARMS\n")
    m = read_cahv(lab)
    assert np.allclose([m["fx"], m["fy"], m["cx"], m["cy"]], [cam.fx, cam.fy, cam.cx, cam.cy], atol=1e-4)
    assert np.allclose(m["R_cam_in_ref"], R, atol=1e-8)
    X = np.array([[30.0, -20.0, 400.0]]) @ R.T + C  # point in the reference frame
    d = X[0] - C
    u = (d @ H) / (d @ A)
    p = (X - C) @ m["R_cam_in_ref"]
    assert abs(PinholeCamera(m["fx"], m["fy"], m["cx"], m["cy"], 2108, 1533).project(p)[0][0, 0] - u) < 1e-6
