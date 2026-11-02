"""The TRN §17 data-source registry, in code.

Entry points to archives/search tools (not deep links); resolve specific products with the
access tools. License is recorded per product downstream (NASA/USGS public domain; ESA PSA
under ESA terms — review before redistribution).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpec:
    key: str
    sensor: str
    gsd_m: float | None
    coverage: str
    access_url: str
    tool: str
    license: str
    role: str


SOURCES: dict[str, SourceSpec] = {
    "ctx_global": SourceSpec(
        "ctx_global", "CTX", 5.0, "near-global",
        "https://murray-lab.caltech.edu/CTX/", "direct",
        "public (cite Murray Lab)", "global tier, primary SSL corpus",
    ),
    "ctx_rdr": SourceSpec(
        "ctx_rdr", "CTX", 6.0, "global",
        "https://ode.rsl.wustl.edu/mars/", "ODE", "NASA public domain", "fill / fresh",
    ),
    "hirise_rdr": SourceSpec(
        "hirise_rdr", "HiRISE", 0.25, "spot",
        "https://www.uahirise.org/", "UAHiRISE/ODE", "NASA public domain",
        "local precision tier",
    ),
    "hirise_dtm": SourceSpec(
        "hirise_dtm", "HiRISE", 1.0, "spot",
        "https://astrogeology.usgs.gov/", "Astropedia", "NASA/USGS public domain",
        "geometric channels (slope/hillshade/roughness)",
    ),
    "m2020_trn_ctx_dtm": SourceSpec(
        "m2020_trn_ctx_dtm", "CTX", 6.0, "Jezero",
        "https://astrogeology.usgs.gov/search/map/mars_2020_terrain_relative_navigation_ctx_dtm_mosaic",
        "Astropedia", "public", "TRN reference DTM",
    ),
    "m2020_trn_hirise_dtm": SourceSpec(
        "m2020_trn_hirise_dtm", "HiRISE", 1.0, "Jezero",
        "https://astrogeology.usgs.gov/search/map/mars_2020_terrain_relative_navigation_hirise_dtm_mosaic",
        "Astropedia", "public", "TRN reference DTM",
    ),
    "hrsc": SourceSpec(
        "hrsc", "HRSC", 12.5, "large",
        "https://psa.esa.int/", "PSA/FU-Berlin", "ESA terms - review",
        "mid-tier geometry, viewpoint diversity",
    ),
    "mola_megdr": SourceSpec(
        "mola_megdr", "MOLA", 463.0, "global",
        "https://pds-geosciences.wustl.edu/missions/mgs/", "ODE", "NASA public domain",
        "datum / elevation control",
    ),
    "themis_ti": SourceSpec(
        "themis_ti", "THEMIS", 100.0, "global",
        "https://themis.asu.edu/", "JMARS", "public (cite ASU)",
        "auxiliary target (thermal inertia), Head C",
    ),
    "crism_mtrdr": SourceSpec(
        "crism_mtrdr", "CRISM", None, "targeted",
        "https://pds-geosciences.wustl.edu/missions/mro/crism.htm", "ODE",
        "NASA public domain", "auxiliary target (mineral), Head C",
    ),
    # Real descent imagery (nav-relevant vs PR footage disambiguated, TRN §17.2)
    "lcam": SourceSpec(
        "lcam", "LCAM", None, "Jezero",
        "https://pds-geosciences.wustl.edu/m2020/", "PDS Geosciences",
        "NASA public domain", "PRIMARY end-to-end Jezero validation",
    ),
    "mardi": SourceSpec(
        "mardi", "MARDI", None, "Gale",
        "https://pds-imaging.jpl.nasa.gov/search/", "PDS Imaging", "NASA public domain",
        "descent style/noise modeling; separate Gale demonstrator",
    ),
}


def get_source(key: str) -> SourceSpec:
    if key not in SOURCES:
        raise KeyError(f"unknown source {key!r}; known: {sorted(SOURCES)}")
    return SOURCES[key]
