# About the Study
The paper asks whether selection among protocells can keep a growing set of catalytic types working when the catalysts are also the replicators. A parameter h, the fraction of new catalysts copied from existing ones rather than read out of a genome, runs from h = 1 (ribozyme protocell) to h = 0 (translated workforce). The code simulates both ends and everything in between, and reproduces every figure and number in the paper.

## Citation
Please cite the paper and the archived release: [Zenodo DOI]. Citation metadata are in `CITATION.cff`

# About the Code
The repository holds files to run simulations and generate relevant results and figures for the "De-Darwinizing the catalytic workforce: the genome as the original germ line" manuscript by Shuvo, Burnetti, and Ratcliff. The included files are:
- `hmodel.py`: Stochastic protocell model and analytical helpers. Defines parameters and fitness, reproduction, and simulation files.
- `make_figures.py`: Simulates the coordination problem and de-Darwinization through translation and multilevel selection. Generates `Fig. 2` and `Fig. 3` of the manuscript. Utilizes functions in `hmodel.py`.
- `fixed_points_stability.py`: Simulates de-Darwinization as a continuum. Generates `Fig. 4` of the manuscript.
- `kstar_invasion.py`: Simulates ceiling and invasion. Generates `Fig. 5` of the manuscript. Utilizes functions in `hmodel.py`.
- `test_endpoints.py`: Checks whether h = 1 and h = 0 reproduce the original simulations exactly (pass/fail)
- `make_supplement.py`: Sensitivity analysis (Fig. S1)
- `make_supplement_chromosome.py`: Reversible vs permanent de-Darwinization (Fig. S2)
- `make_supplement_hmodel.py`: Fig. 3C, D regenerated from the h-model (Fig. S3)
- `figdata.py`: Helper that writes the numbers behind each figure to `data/`.

`data/` holds the processed numbers behind each figure, not raw simulation output:
- `fig2.csv`, `fig3.csv`, `fig4.csv`, `fig5.csv`, `fig_S1.csv`, `fig_S2.csv`, `fig_S3.csv`: one table per figure with columns `panel`, `series`, `x`, `y`, `yerr` (`yerr` is the standard deviation across replicates where error bars are drawn).
- `*_output.txt`: the printed tables from the scripts (complexity ceilings, invasion fitness, critical complexity, evolutionarily stable h, minimum benefit of a new catalyst, endpoint test).

## How to use
Run any script with `python <file>.py` (except `hmodel.py`)
 Edit parameters in `hmodel.py` (class `Par`).
Set `print_results = False` in `fixed_points_stability.py` or `kstar_invasion.py` to skip the printed numbers.

## Required Python Version
This code is written using Python 3.11. Any recent version of Python should be able to run the code.

## Required libraries
The simulation primarily uses the following libraries. Please ensure you have the following libraries.
- `numpy`
- `scipy`
- `matplotlib`

## Installation
Run `pip install -r requirements.txt` to install the required libraries

## Reproducing the results
Run:
`pip install -r requirements.txt`
`mkdir -p data`
`python test_endpoints.py`
`python fixed_points_stability.py`
`python kstar_invasion.py`
`python make_figures.py`
`python make_supplement.py`
`python make_supplement_chromosome.py`
`python make_supplement_hmodel.py`

## Acknowledgement
This repository relates to a manuscript originally written and simulated by WC Ratcliff and AJ Burnetti, later expanded by MFR Shuvo under WC Ratcliff's supervision. Claude (Anthropic) was used to help write and test the code.

## Contact
- Md Fahimur Rahman Shuvo, md.shuvo@ufl.edu, rahman.fahimur21@gmail.com
- Corresponding author: William C. Ratcliff, ratcliff@gatech.edu.
