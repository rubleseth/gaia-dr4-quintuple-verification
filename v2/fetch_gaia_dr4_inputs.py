#!/usr/bin/env python3
"""
Executable retrieval script for exact Gaia DR4 primary inputs used in
Independent Verification of SDSS J023012.18-010106.8 (v2).
Target IDs: A = 2499706292378631040, B = 2499706288084200832.
Data Release: ESA Gaia DR4 (released 2026-12-02, ref_epoch = J2017.5).
"""
import hashlib, json, os, urllib.parse, urllib.request

UA = "EmptySpaceLab-Gaia-DR4-verification/2.0"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
IDS = "2499706292378631040, 2499706288084200832"

os.makedirs("work/data", exist_ok=True)

def fetch_bytes(url, data=None, timeout=120):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()

def tap_json(query):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}).encode()
    res = json.loads(fetch_bytes(GAIA_TAP, data=data, timeout=90).decode())
    cols = [m["name"] for m in res["metadata"]]
    return [dict(zip(cols, r)) for r in res["data"]]

print("1. Querying ESA Gaia DR4/DR3 TAP tables...")
tables = {
    "gaiadr4.gaia_source": f"SELECT * FROM gaiadr4.gaia_source WHERE source_id IN ({IDS})",
    "gaiadr4.nss_two_body_orbit": f"SELECT * FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({IDS})",
    "gaiadr4.nss_multiple_orbits": f"SELECT * FROM gaiadr4.nss_multiple_orbits WHERE source_id IN ({IDS})",
    "gaiadr4.nss_masses": f"SELECT * FROM gaiadr4.nss_masses WHERE source_id IN ({IDS})",
    "gaiadr4.all_source_rvs": f"SELECT * FROM gaiadr4.all_source_rvs WHERE source_id IN ({IDS})",
    "gaiadr4.all_source_flags": f"SELECT * FROM gaiadr4.all_source_flags WHERE source_id IN ({IDS})",
    "gaiadr4.spurious_signal": f"SELECT * FROM gaiadr4.spurious_signal WHERE source_id IN ({IDS})",
    "gaiadr3.gaia_source": f"SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, ruwe, phot_g_mean_mag, bp_rp, radial_velocity, radial_velocity_error, rv_nb_transits, rv_renormalised_gof, rv_chisq_pvalue, non_single_star, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude FROM gaiadr3.gaia_source WHERE source_id IN ({IDS})",
    "gaiadr3.nss_two_body_orbit": f"SELECT * FROM gaiadr3.nss_two_body_orbit WHERE source_id IN ({IDS})",
}
out = {name: tap_json(q) for name, q in tables.items()}
with open("work/data/gaia_live_query.json", "w") as f:
    json.dump(out, f, indent=2)

print("2. Downloading ESA Gaia DR4 DataLink epoch products...")
dl_targets = [
    ("work/data/gaia_EPOCH_RVS_SINGLE_DATAMODEL_GAIA.bin",
     "https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+2499706292378631040,Gaia+DR4+2499706288084200832&RETRIEVAL_TYPE=EPOCH_PARAMETERS_RVS_SINGLE&DATA_STRUCTURE=DATAMODEL_GAIA&FORMAT=csv"),
    ("work/data/gaia_EPOCH_ASTROMETRY_A.bin",
     "https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+2499706292378631040&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv"),
    ("work/data/gaia_EPOCH_ASTROMETRY_B.bin",
     "https://gea.esac.esa.int/data-server/data?ID=Gaia+DR4+2499706288084200832&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv"),
]
for path, url in dl_targets:
    raw = fetch_bytes(url, timeout=120)
    with open(path, "wb") as f:
        f.write(raw)
    print(f"  Saved {path} ({len(raw)} B, sha256={hashlib.sha256(raw).hexdigest()})")
print("Done.")
