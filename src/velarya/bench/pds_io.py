"""Minimal readers for PDS3 / VICAR images (MIPL products: M2020 EDL cams, MSL MARDI RDRs).

Handles an attached PDS3 label (``^IMAGE = n`` records of ``RECORD_BYTES``), a detached ``.LBL``
(``^IMAGE = ("FILE.IMG", n)``) and a bare VICAR label (``LBLSIZE=``). 8-bit band-sequential or
band-interleaved data; returns float32 grayscale in [0,1] (band mean) plus the parsed keywords.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def _parse_odl(text: str) -> dict:
    """Flat keyword map; keys inside ``OBJECT = IMAGE`` are prefixed ``IMAGE.``."""
    out: dict = {}
    stack: list[str] = []
    for raw in text.splitlines():
        line = raw.split("/*")[0].strip()
        if not line or "=" not in line:
            if line == "END":
                break
            continue
        k, v = (s.strip() for s in line.split("=", 1))
        if k == "OBJECT":
            stack.append(v)
            continue
        if k == "END_OBJECT":
            if stack:
                stack.pop()
            continue
        key = ".".join(stack + [k]) if stack else k
        out[key] = v.strip('"')
    return out


def _parse_vicar(head: bytes) -> dict:
    s = head.decode("latin-1")
    return {m.group(1): m.group(2).strip("'") for m in re.finditer(r"(\w+)=('[^']*'|\S+)", s)}


def read_pds_image(path: str | Path, label_path: str | Path | None = None) -> tuple[np.ndarray, dict]:
    path = Path(path)
    raw = path.read_bytes()
    head = raw[:65536].decode("latin-1", errors="replace")
    if head.lstrip().startswith(("PDS_VERSION_ID", "ODL_VERSION_ID")) or "RECORD_BYTES" in head[:4096]:
        lab = _parse_odl(head)
        rb = int(lab["RECORD_BYTES"])
        ptr = lab.get("^IMAGE", "1")
        rec = int(re.findall(r"\d+", ptr)[-1])
        offset = (rec - 1) * rb
    elif head.startswith("LBLSIZE"):
        v = _parse_vicar(raw[:4096])
        lab = {"IMAGE.LINES": v["NL"], "IMAGE.LINE_SAMPLES": v["NS"], "IMAGE.BANDS": v.get("NB", "1"),
               "IMAGE.BAND_STORAGE_TYPE": {"BSQ": "BAND_SEQUENTIAL", "BIL": "LINE_INTERLEAVED",
                                           "BIP": "SAMPLE_INTERLEAVED"}.get(v.get("ORG", "BSQ"), "BAND_SEQUENTIAL")}
        offset = int(v["LBLSIZE"])
    else:
        if label_path is None:
            label_path = path.with_suffix(".LBL")
        lab = _parse_odl(Path(label_path).read_text(errors="replace"))
        rb = int(lab.get("RECORD_BYTES", "1"))
        rec = int(re.findall(r"\d+", lab.get("^IMAGE", "1"))[-1])
        offset = (rec - 1) * rb if "BYTES" not in lab.get("^IMAGE", "") else rec - 1
    nl = int(lab["IMAGE.LINES"])
    ns = int(lab["IMAGE.LINE_SAMPLES"])
    nb = int(lab.get("IMAGE.BANDS", "1"))
    bits = int(lab.get("IMAGE.SAMPLE_BITS", "8"))
    if bits != 8:
        raise ValueError(f"only 8-bit supported (got {bits})")
    data = np.frombuffer(raw, np.uint8, count=nl * ns * nb, offset=offset)
    org = lab.get("IMAGE.BAND_STORAGE_TYPE", "BAND_SEQUENTIAL")
    if org == "LINE_INTERLEAVED":
        cube = data.reshape(nl, nb, ns).transpose(1, 0, 2)
    elif org == "SAMPLE_INTERLEAVED":
        cube = data.reshape(nl, ns, nb).transpose(2, 0, 1)
    else:
        cube = data.reshape(nb, nl, ns)
    return cube.astype(np.float32).mean(0) / 255.0, lab
