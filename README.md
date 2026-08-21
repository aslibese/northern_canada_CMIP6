# A Process-Based Evaluation and Filtering of CMIP6 Models for Northern Canada
This repository contains the Jupyter notebooks used to compute the metrics and generate the figures presented in the manuscript "A Process-Based Evaluation and Filtering of CMIP6 Models for Northern Canada" by Bese, Leduc, and Logan.

The workflow is configured through `data/config.yml`. The `data/` directory also includes:
- Shapefiles for basin and land region definitions
- Transient Climate Response (TCR) values for CMIP6 models (from the Supplementary Information of Hausfather et al., 2022)

Instructions to reproduce the analysis are provided below. Data can be made available upon request.

## 1. Postprocess CMIP6 and reference datasets
Postprocessing consists of:
- Regridding monthly CMIP6 and reference datasets to a common 0.5° horizontal resolution
- Applying a land–sea mask derived from the GLORYS12 dataset
- Computing spatial averages over predefined basins and land regions

The resulting output is a NetCDF file for each model and reference product, with:
- Dimensions: `region`, `time`
- Variables: `siconc`, `tas_land`, `tas_ocean`

## 2. Multi-model lagged correlation analysis to quantify basin-land coupling
Run `code/correlation.ipynb`

## 3. Evaluation of sea ice model performance
Run `code/performance.ipynb`

## 4. Performance-based filtering
Run `code/filtering.ipynb`

## 5. Comparison of projected warming across model subsets
Run `code/future_warming.ipynb`

## Citation
If you use this code, please cite this software release:

Bese, A., Leduc, M., & Logan, T. (2026). *Analysis code for "A Process-Based Evaluation and Filtering of CMIP6 Models for Northern Canada"* (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.22047212

Once the associated article is published, citation information will be updated accordingly.
