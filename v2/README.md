# Gaia DR4 candidate quintuple: independent verification (v2)

**SDSS J023012.18-010106.8** — independent, AI-assisted, exploratory analysis by Seth Ruble / Project Empty Space, responding to Ricardo Pinho's candidate system. Original discovery work: [rpinho/planet-hunt](https://github.com/rpinho/planet-hunt/tree/84d3c23e1baac8a6e63ca0ad5d46ed86bfe03420/gaia_dr4/wave3_quintuple). This is not peer-reviewed, nor a claim to have discovered the system.

## Result and correction

The Gaia DR4 catalog supports a triple (A) and binary (B) with consistent orbital-corrected parallaxes. Whether those two subsystems are gravitationally bound remains unresolved.

The original bit-56-only, fixed-shape fit gave Delta gamma = gamma_A - gamma_B = +3.22 ± 0.66 km/s. A stricter selection (9 A and 10 B epochs, no reblending/deblending or listed ambiguity flags and projected across-scan separation greater than 1.8 arcsec) gives +2.64 ± 0.68 km/s, conditional on the fitted orbital shape. A free seven-parameter A fit using the bit-56-clear subset alone gives +2.64 ± 1.23 km/s, with B's shape partly fixed by its catalog orbit. Compare the nominal projected maximum relative radial speed of 2.21 ± 0.07 km/s. The earlier nominal tension is not robust to selection and modeling. Bit 56 clear is not proof of zero contamination; the stricter cut is a sensitivity test, not a verified unblended sample. Bit 54 differs between A and B; residual motion effects are not excluded. Neither binding nor nonbinding is established.

2MASS historical relative motion is consistent with Gaia but has large uncertainty; it does not independently establish the precise relative tangential speed. Monte Carlo bound fractions depend on modeling and geometry, not calibrated probabilities of physical binding. Resolved high-resolution spectra and further astrometry remain the most useful follow-up.

## Reproduction

From the v2 directory, using Python 3.11 and a virtual environment:
```sh
python -m pip install -r requirements.txt
mkdir -p work/data work/figures
unzip gaia_dr4_raw_inputs_exact.zip -d work/data
python reconciled_verification_v2.py
python make_figures_v2.py
```

The original archive contains exact saved Gaia response bytes and the associated input manifest/logs. All ten original manifest entries were independently checked against the supplied archive and scripts before release. The analysis was then successfully rerun from these saved inputs in a separate Python 3.12.16 environment (NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8); the headline values and epoch counts reproduced at the stated precision. The local run is in logs/local_rerun.log and reconciled_v2_results.json. Figure generation also ran successfully; some plot labels/values are manually specified in the supplied plotting code rather than read directly from the results JSON. The supplied PDF has a malformed bullet/table fragment on page 2; the text copy repairs that fragment. The retrieval script differs from the original manifest only in using a descriptive project User-Agent. This modification is recorded in the release checksums; the original manifest is retained as historical evidence. Live archive retrieval was not independently rerun in this environment; the numerical reproduction uses the supplied archived bytes. The 2MASS values are transcribed from the reported catalog entries and are not independently re-queried here.

## Credits and data rights

Credit: ESA/Gaia/DPAC. Data from the ESA Gaia mission were processed by the Gaia Data Processing and Analysis Consortium, with funding from national institutions participating in the Gaia Multilateral Agreement. See [Gaia DR4 credit and citation instructions](https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/), [Gaia mission](https://www.cosmos.esa.int/gaia), [DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium), [Gaia DR4 papers](https://www.cosmos.esa.int/web/gaia/dr4-papers), and [data license](https://www.cosmos.esa.int/web/gaia-users/license). Gaia data retain the CC BY-NC 3.0 IGO terms. This repository is for noncommercial scientific verification; third-party data are not relicensed. 2MASS PSC data: NASA/IPAC Infrared Science Archive, University of Massachusetts and IPAC/Caltech.
