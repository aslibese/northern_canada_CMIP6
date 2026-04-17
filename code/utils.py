import os
import re
import string
import colorsys
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Union
from collections import defaultdict

import numpy as np
import xarray as xr
import pandas as pd
from scipy import stats

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb, to_hex, Normalize
from matplotlib.projections import PolarAxes

import mpl_toolkits.axisartist.grid_finder as gf
from mpl_toolkits.axisartist.floating_axes import FloatingSubplot, GridHelperCurveLinear

import cartopy.crs as ccrs

import figanos.matplotlib as fg

from xclim import sdba
from xclim.core.units import convert_units_to


fg.utils.set_mpl_style('ouranos')


"""
Helper dictionaries
"""
seasons_to_months = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
}

var_map = {
    "tas": ["2m air temperature", "°C"],
    "tas_land": ["2m air temperature over land", "°C"],
    "tas_ocean": ["2m air Temperature over ocean", "°C"],
    "siconc": ["Sea ice concentration", "%"],
}

month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

color_dict = fg.utils.categorical_colors()
color_dict = {k.upper(): v for k, v in color_dict.items()}


"""
Functions
"""
def _drop_bounds(ds: xr.Dataset) -> xr.Dataset:
    """
    Drop bounds variables from the dataset.
    """
    bounds_vars = [v for v in ds.variables if v.endswith("_bounds") or v.endswith("_bnds")]
    return ds.drop_vars(bounds_vars, errors='ignore')


def combine_cmip6_files(
    hist_dir: Path,
    ssp_dir: Path,
    hist_group: str,
    ssp_group: str,
    model: str,
    member: str,
    variable: str,
    chunks: Optional[Dict[str, int]] = None,
) -> xr.Dataset:
    """
    Combine historical and scenario CMIP6 files for the given parameters.
    """
    hist_path = hist_dir.joinpath(f"{hist_group}/{model}/historical/{member}/mon/{variable}")
    ssp_path  = ssp_dir.joinpath(f"{ssp_group}/{model}/ssp370/{member}/mon/{variable}")

    hist_files = sorted(hist_path.glob("*.nc"))
    ssp_files  = sorted(ssp_path.glob("*.nc"))

    if not hist_files:
        raise FileNotFoundError(f"No historical files found for {model}, {member}, {variable}.")
    if not ssp_files:
        raise FileNotFoundError(f"No SSP370 files found for {model}, {member}, {variable}.")

    all_files = hist_files + ssp_files

    for p in all_files:
        assert member in p.name, f"Wrong member in file list: {p}"

    ds = xr.open_mfdataset(
        all_files, 
        combine='by_coords', 
        chunks=chunks, 
        preprocess=_drop_bounds,
    )

    ds = ds.sortby("time")

    # to fix FGOALS issue, 2015-01-16 time stamp is 13:00
    # make all monthly timestamps identical: YYYY-MM-16 12:00:00 (keeps calendar type)
    t = ds.time.values

    if np.issubdtype(t.dtype, np.datetime64):
        # standard numpy/pandas datetime case
        t_pd = pd.to_datetime(t)
        new_time = np.array([
            np.datetime64(pd.Timestamp(year=tt.year, month=tt.month, day=16, hour=12))
            for tt in t_pd
        ])
    else:
        # cftime case
        T = t[0].__class__
        new_time = np.array([
            T(tt.year, tt.month, 16, 12, 0, 0, has_year_zero=getattr(tt, "has_year_zero", True))
            for tt in t
        ], dtype=object)

    ds = ds.assign_coords(time=new_time)

    # drop any duplicates created by the normalization (keep first)
    if np.issubdtype(ds.time.values.dtype, np.datetime64):
        ym = pd.to_datetime(ds.time.values).year * 100 + pd.to_datetime(ds.time.values).month
    else:
        ym = np.array([tt.year * 100 + tt.month for tt in ds.time.values])

    _, keep = np.unique(ym, return_index=True)
    ds = ds.isel(time=np.sort(keep))

    return ds


def prepare_variables(ds, ds_glorys):
    """
    Prepare the dataset by masking siconc and creating tas_ocean and tas_land variables.
    """
    # drop the "siconc" variable if it exists
    if "siconc" in ds.data_vars and "siconc-masked" in ds.data_vars:
        ds['siconc'] = ds['siconc-masked']
        ds = ds.drop_vars('siconc-masked')
        print(f"Replaced siconc with siconc-masked.")

    # add tas-ocean and tas-land variables
    if "tas" in ds.data_vars:
        ds['tas_ocean'] = xr.where(ds_glorys['mask'] < 0.50, np.nan, ds['tas'])
        ds['tas_land'] = xr.where(ds_glorys['mask'] >= 0.50, np.nan, ds['tas'])

        attrs = {
            'cell_measures': 'area: areacella',
            'cell_methods': 'area: time: mean',
            'units': 'K'
        }
        ds['tas_ocean'].attrs.update(attrs)
        ds['tas_land'].attrs.update(attrs)
        ds['tas_ocean'].attrs['long_name'] = 'Near-Surface Air Temperature over Ocean'
        ds['tas_land'].attrs['long_name'] = 'Near-Surface Air Temperature over Land'

        ds = ds.assign(
            tas=convert_units_to(ds["tas"], "degC"),
            tas_ocean=convert_units_to(ds["tas_ocean"], "degC"),
            tas_land=convert_units_to(ds["tas_land"], "degC")
        )
    return ds


def make_clim(ds, start, end):
    """
    Calculate the monthly climatology for a specified period and return as a dataset.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset containing the variable of interest.
    start_year : int | str
        The start year of the period.
    end_year : int | str
        The end year of the period.

    Returns
    -------
    xr.Dataset
        The dataset containing the monthly climatology of all the variables for the specified period.
    """
    start = int(start)
    end = int(end)

    min_year = int(ds.time.dt.year.min().item())
    max_year = int(ds.time.dt.year.max().item())

    slice_start = max(start, min_year)
    slice_end = min(end, max_year)
    if slice_start != start or slice_end != end:
        print(f"Warning: for {ds.attrs['source_id']} requested climatology period {start}-{end} is outside the data range {min_year}-{max_year}. Using {slice_start}-{slice_end} instead.")

    ds_clim = ds.sel(time=slice(str(slice_start), str(slice_end))).groupby('time.month').mean(dim='time', skipna=True)
    
    return ds_clim


def _adjust_colour_tone(color, factor=1.0):
    """
    Adjusts the tone (brightness) of a given colour.
    
    Parameters
    ----------
    color : str or tuple
        A color string (e.g. '#1f77b4') or an RGB tuple.
    factor : float
        Factor to adjust tone; less than 1 darkens, greater than 1 lightens.
    
    Returns
    -------
    str
        The adjusted color as a hex string.
    """
    rgb = np.array(to_rgb(color))
    adjusted_rgb = np.clip(rgb * factor, 0, 1)
    return to_hex(adjusted_rgb)


def get_model_colours(models):
    """
    Assigns a unique color to each model. If a model is not in color_dict, assigns a random color based on its prefix.
    """
    prefix_counts = {}      
    model_colors = {}

    for model in models:
        prefix = model.split("-", 1)[0].upper()  # 'IPSL', 'EC', 'CMCC' etc.

        base_color = None
        for k, v in color_dict.items():
            if k.split("-", 1)[0] == prefix:
                base_color = v
                break
        if base_color is None:
            base_color = to_hex(np.random.rand(3))
            color_dict[prefix] = base_color
            print(f"Assigned random color {base_color} to model prefix '{prefix}'.")

        idx = prefix_counts.get(prefix, 0)
        prefix_counts[prefix] = idx + 1

        factor = max(0, 1 - 0.2 * idx)
        adjusted = _adjust_colour_tone(base_color, factor=factor)

        while adjusted in model_colors.values():
            factor *= 0.9
            adjusted = _adjust_colour_tone(base_color, factor=factor)

        model_colors[model] = adjusted

    return model_colors


def compute_BN_abs(
        reg_clim_cmip6: Dict[Tuple[str, str], xr.Dataset],
        ds_reg_clim_ref: xr.Dataset,
        models_map: List[Dict[str, Any]],  
        variables: Optional[List[str]] = None,
        regions: Optional[List[str]] = None,
        eps: float = 1e-8
        ):
    """
    Compute the absolute normalized bias (|B_N|) for each model, variable, and region.
    
    Parameters
    ----------
    reg_clim_cmip6 : Dict[Tuple[str, str], xr.Dataset]
        Dictionary mapping (model, member) to their regional climatology datasets.
    ds_reg_clim_ref : xr.Dataset
        Dataset containing the reference regional climatology.
    models_map : List[Dict[str, Any]]
        List of dictionaries with model information, each containing 'Model' and 'Members' keys.
    variables : Optional[List[str]], optional
        List of variable names to compute |B_N| for. If None, all variables in ds_reg_clim_ref are used.
    regions : Optional[List[str]], optional
        List of region names to compute |B_N| for. If None, all regions in ds_reg_clim_ref are used.
    eps : float, optional
        Small value to avoid division by zero when standard deviation is very small.
    
    Returns
    -------
    bias_dict : defaultdict
        Nested dictionary structure: bias_dict[region][variable][model] = |B_N| value.
    """

    sorted_models_map = sorted(models_map, key=lambda d: d["model"])

    bias_dict = defaultdict(lambda: defaultdict(dict))      # region -> variable -> model -> float
    ref_std_dict = defaultdict(lambda: defaultdict(float))  # region -> variable -> float

    region_list = regions if regions is not None else ds_reg_clim_ref["region"].values
    var_list = variables if variables is not None else list(ds_reg_clim_ref.data_vars)

    for region in region_list:
        for var in var_list:
            ref_da = ds_reg_clim_ref[var].sel(region=region)

            # compute reference scalars once per (region, var)
            mean_ref = ref_da.mean(dim="month", skipna=True).compute()
            std_ref  = ref_da.std(dim="month", skipna=True).compute()

            ref_std_dict[region][var] = float(std_ref.item())

            # denom as a scalar DataArray (NaN if std too small)
            denom = std_ref.where(std_ref > eps)

            for m_info in sorted_models_map:
                model = m_info["model"]
                member = m_info["member"]

                mod_da = reg_clim_cmip6[(model, member)][var].sel(region=region)
                mean_mod = mod_da.mean(dim="month", skipna=True)

                abs_BN = np.abs(((mean_mod - mean_ref) / denom))

                bias_dict[region][var][model] = float(abs_BN.compute().item())

    return bias_dict, ref_std_dict


def plot_annual_cycle(
    reg_clim_cmip6: Dict[Tuple[str, str], xr.Dataset],
    ds_reg_clim_ref: xr.Dataset,
    models_map: List[Dict[str, Any]],  
    ref_name: str,
    save_dir: str,
    variables: Optional[List[str]] = None,
    regions: Optional[str] = None,
):  

    sorted_models_map = sorted(models_map, key=lambda d: d['model'])
    models = [m["model"] for m in sorted_models_map]
    model_clrs = get_model_colours(models)

    for region in regions if regions is not None else ds_reg_clim_ref.region.values:
        for var in variables if variables is not None else ds_reg_clim_ref.data_vars:
            fig, ax = plt.subplots(figsize=(12, 6)) 
            ref_da = ds_reg_clim_ref[var].sel(region=region)
            ax.plot(ref_da.month, ref_da, color="black", lw=2.5, label=ref_name)
            handles = [Line2D([], [], color="black", markersize=3, alpha=1, linestyle='-', linewidth=5, label=ref_name)]

            for m_info in sorted_models_map:
                model  = m_info["model"]
                member = m_info["member"]
                mod_da = reg_clim_cmip6[(model, member)][var].sel(region=region)
                ax.plot(mod_da.month.values, mod_da.values, color=model_clrs[model], alpha=0.9, linewidth=1)
                handle_mod = Line2D([], [], color=model_clrs[model], markersize=3, alpha=1, linestyle='-', linewidth=5, label=model)
                handles.append(handle_mod)            

            ax.set_xticks(np.arange(1, 13))
            ax.set_xticklabels(month_names, fontsize=11)
            ax.set_ylabel(f"{var_map[var][0]} ({var_map[var][1]})", fontsize=10.5)
            ax.set_ylim(0, 100)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(10))
            ax.tick_params(axis='y', labelsize=10)
            ax.grid(True, linestyle='--', linewidth=0.5)
            ax.grid(which='minor', axis='y', linestyle='--', linewidth=0.5)
            ax.spines["right"].set_visible(True)
            ax.spines["top"].set_visible(True)
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.07, 1.04), frameon=False, fontsize=9)
            fig.suptitle(f'{var}, {region.replace("_", " ")} (1991-2020)', fontsize=13, y=1)
            fig.tight_layout()

            save_path = Path(save_dir).joinpath(ref_name, f"{region.replace(" ", "")}_{var}_annualcycle_{ref_name}.png")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Annual cycle saved to {save_path}")


def plot_taylor_diagram(
    reg_clim_cmip6,
    ds_reg_clim_ref,
    models_map,  
    ref_name,
    save_dir,
    var,
    regions=None,
):  
    """
    Plot only the Taylor diagram for the given variable and region (spatially averaged).
    """

    plot_kw = {"reference": {"marker": "*", "color": "black", "label": ref_name, "alpha": 1}}    

    sorted_models_map = sorted(models_map, key=lambda d: d['model'])
    models = [m["model"] for m in sorted_models_map]
    model_clrs = get_model_colours(models)

    # compute |B_N| once 
    bias_abs, _ = compute_BN_abs(
        reg_clim_cmip6=reg_clim_cmip6,
        ds_reg_clim_ref=ds_reg_clim_ref,
        models_map=models_map,
        variables=variables,
        regions=regions
    )

    rmses_total    = defaultdict(lambda: defaultdict(dict))  # E_N (uncentered)

    for region in regions if regions is not None else ds_reg_clim_ref.region.values:
        ref_da = ds_reg_clim_ref[var].sel(region=region)
        ref_da = ref_da.assign_attrs({"units": ds_reg_clim_ref[var].attrs['units']})

        td_data = {}
        for m_info in sorted_models_map:
            model  = m_info["model"]
            member = m_info["member"]

            mod_da = reg_clim_cmip6[(model, member)][var].sel(region=region)
            mod_da = mod_da.assign_attrs({"units": ds_reg_clim_ref[var].attrs['units']})

            taylor_da = sdba.measures.taylordiagram(sim=mod_da, ref=ref_da, dim=("month"), normalize=True)
            td_data[model] = taylor_da

            taylor_da = taylor_da.compute()
            EN_prime = np.sqrt(
                taylor_da.sel(taylor_param="ref_std").item()**2
                + taylor_da.sel(taylor_param="sim_std").item()**2
                - 2
                * taylor_da.sel(taylor_param="ref_std").item()
                * taylor_da.sel(taylor_param="sim_std").item()
                * taylor_da.sel(taylor_param="corr").item()
            )
            BN_abs = bias_abs[region][var][model]
            EN = np.sqrt(EN_prime**2 + BN_abs**2)

            rmses_total[region][var][model] = EN

            plot_kw[model] = {"marker": "*", "color": model_clrs[model], "label": model, "alpha": 1}

        # plot the Taylor diagram
        fg.taylordiagram(
            data=td_data,
            std_range=(0, 1.2),
            contours=5,
            contours_kw={"colors": "dimgrey"},
            std_label='Standard deviation (normalized)',
            plot_kw=plot_kw,
            legend_kw=None
        )
        plt.legend(loc="center left", bbox_to_anchor=(1.17, 0.5), fontsize=10) 

        save_path = Path(save_dir).joinpath(ref_name.replace("/", "-"), f"{region.replace(" ", "")}_{var}_taylor_{ref_name.replace("/", "-")}.png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Taylor diagram saved to {save_path}")

    return rmses_total


def plot_annual_cycle_multipanel(
    reg_clim_cmip6,
    ds_reg_clim_ref,
    models_map,
    ref_name,
    save_dir,
    var: str,
    regions=None,
):
    """
    Annual cycle: 4 rows x 2 columns.
      - 7 basins in the first 7 panels
      - 8th panel reserved for a single legend
    """

    figsize = (16, 18)

    sorted_models_map = sorted(models_map, key=lambda d: d["model"])
    models = [m["model"] for m in sorted_models_map]

    model_clrs = get_model_colours(models)

    if regions is None:
        regions = list(ds_reg_clim_ref.region.values)
    else:
        regions = list(regions)
    if len(regions) != 7:
        raise ValueError(f"Expected exactly 7 regions (basins), got {len(regions)}.")

    fig, axs = plt.subplots(nrows=4, ncols=2, figsize=figsize, constrained_layout=False)
    axs = axs.ravel()

    letters = [f"{chr(97+i)})" for i in range(7)] 

    # plot basin panels
    for i, region in enumerate(regions):
        ax = axs[i]

        # panel label
        ax.text(-0.1, 1.17, letters[i], transform=ax.transAxes,
                ha="left", va="top", fontsize=14, fontweight="bold")

        # basin subtitle
        ax.set_title(region.replace("_", " "), fontsize=14, fontweight="bold", loc="left", pad=20)

        # reference
        ref_da = ds_reg_clim_ref[var].sel(region=region)
        ax.plot(ref_da.month.values, ref_da.values, color="black", lw=2.8, zorder=5)

        # models
        for m_info in sorted_models_map:
            model  = m_info["model"]
            member = m_info["member"]
            mod_da = reg_clim_cmip6[(model, member)][var].sel(region=region)
            ax.plot(mod_da.month.values, mod_da.values,
                    color=model_clrs[model], alpha=0.9, linewidth=1.1, zorder=3) 

        ax.set_xlim(1, 12)
        ax.set_xticks(np.arange(1, 13))
        ax.set_xticklabels(month_names, fontsize=10)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(10))

        ax.tick_params(axis="y", labelsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
        ax.grid(which="minor", axis="y", linestyle="--", linewidth=0.4, alpha=0.4)

        ax.set_ylabel(f"{var_map[var][0]} ({var_map[var][1]})", fontsize=10.5)

    axs[7].axis("off")

    handles = [Line2D([], [], color="black", alpha=1, linestyle="-", linewidth=8, label=ref_name)]
    handles += [
        Line2D([], [], color=model_clrs[m], alpha=1, linestyle="-", linewidth=8, label=m)
        for m in models
    ]

    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.94, 0.63),
        frameon=False,
        fontsize=15,
        ncol=1,
        handlelength=1.8,
    )

    # leave room on the right for the legend
    fig.subplots_adjust(left=0.05, right=0.86, wspace=0.28, hspace=0.50)

    save_path = Path(save_dir).joinpath(ref_name.replace("/", "-"), f"{var}_annualcycle_multipanel_{ref_name.replace("/", "-")}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Annual cycle figure saved to {save_path}")


def plot_taylor_multipanel(
    reg_clim_cmip6,
    ds_reg_clim_ref,
    models_map,
    ref_name,
    save_dir,
    var: str,
    regions=None
):
    """
    Taylor diagrams: 4 rows x 2 columns (figanos-style).
      - 7 basins in the first 7 panels
      - 8th panel reserved for a single legend
      
    Returns:
      rmses_total 
    """
    std_range = (0, 1.2)
    contours = 5
    contours_kw = {} 
    figsize = (12, 18)

    sorted_models_map = sorted(models_map, key=lambda d: d["model"])
    models = [m["model"] for m in sorted_models_map]
    model_clrs = get_model_colours(models)

    if regions is None:
        regions = list(ds_reg_clim_ref.region.values)
    else:
        regions = list(regions)
    if len(regions) != 7:
        raise ValueError(f"Expected exactly 7 regions (basins), got {len(regions)}.")

    # compute |B_N| once
    bias_abs, _ = compute_BN_abs(
        reg_clim_cmip6=reg_clim_cmip6,
        ds_reg_clim_ref=ds_reg_clim_ref,
        models_map=models_map,
        variables=[var],
        regions=regions,
    )

    rmses_total    = defaultdict(lambda: defaultdict(dict))  # E_N

    def _taylordiagram_embedded(fig, subspec, td_data, colors, basin_title):
        """
        figanos-style Taylor diagram embedded at `subspec`.
        """
        ref_std = float(list(td_data.values())[0].sel(taylor_param="ref_std").values)

        max_std = ref_std
        for da in td_data.values():
            max_std = max(max_std, float(da.sel(taylor_param="ref_std").values))
            max_std = max(max_std, float(da.sel(taylor_param="sim_std").values))

        radius_min = std_range[0] * max_std
        radius_max = std_range[1] * max_std

        transform = PolarAxes.PolarTransform()

        rlocs = np.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0])
        tlocs = np.arccos(rlocs)
        gl1 = gf.FixedLocator(tlocs)
        tf1 = gf.DictFormatter(dict(zip(tlocs, map(str, rlocs))))

        step_map = {
            "Central Arctic Ocean": 0.5,
            "Beaufort Sea": 0.2,
            "Canadian Arctic Archipelago": 0.2,
            "Baffin Bay": 0.2,
            "Davis Strait": 0.3,
            "Labrador Sea": 0.5,
            "Hudson Bay System": 0.2,
        }
        step = step_map.get(basin_title, 0.2)
        rticks = np.arange(
        np.ceil(radius_min / step) * step,
        radius_max + 1e-9,
        step,
        )
        gl2 = gf.FixedLocator(rticks)
        tf2 = gf.DictFormatter({r: f"{r:.1f}" for r in rticks})

        ghelper = GridHelperCurveLinear(
        transform,
        (0, np.pi / 2, radius_min, radius_max),
        grid_locator1=gl1,
        tick_formatter1=tf1,
        grid_locator2=gl2, # STD ticks
        tick_formatter2=tf2, # STD labels
        )

        floating_ax = FloatingSubplot(fig, subspec, grid_helper=ghelper)
        fig.add_subplot(floating_ax)

        # correlation axis (top)
        floating_ax.axis["top"].set_axis_direction("bottom")
        floating_ax.axis["top"].toggle(ticklabels=True, label=True)
        floating_ax.axis["top"].major_ticklabels.set_axis_direction("top")
        floating_ax.axis["top"].label.set_axis_direction("top")
        floating_ax.axis["top"].label.set_text("Correlation")

        floating_ax.axis["left"].toggle(ticklabels=True, label=False)
        floating_ax.axis["left"].set_axis_direction("bottom")  # "X axis"

        floating_ax.axis["right"].set_axis_direction("top")
        floating_ax.axis["right"].toggle(ticklabels=True, label=True)
        floating_ax.axis["right"].major_ticklabels.set_axis_direction("left")
        floating_ax.axis["right"].label.set_text("Standard deviation (normalized)")

        floating_ax.axis["bottom"].set_visible(False)
        floating_ax.grid(visible=True, alpha=0.4)
        floating_ax.set_title(basin_title, fontsize=14, fontweight="bold", pad=28, loc='left')
        floating_ax.title.set_y(1.12)

        ax = floating_ax.get_aux_axes(transform)

        # reference point: black star
        ax.scatter(0, ref_std, marker="*", color="black", s=85, zorder=20, clip_on=False)

        # E'_N contours (centered RMSE) : dotted grey
        if contours:
            radii, angles = np.meshgrid(
                np.linspace(radius_min, radius_max, 160),
                np.linspace(0, np.pi / 2, 160),
            )
            eprime = np.sqrt(ref_std**2 + radii**2 - 2 * ref_std * radii * np.cos(angles))
            ck = {"linestyles": ":", "linewidths": 0.7, "colors": "0.6"} | contours_kw
            ax.contour(angles, radii, eprime, levels=contours, **ck)
            # (no contour labels — cleaner for papers)

        # model points: coloured dots
        for model, da in td_data.items():
            corr = float(da.sel(taylor_param="corr").values)
            if corr < 0:
                continue
            sim_std = float(da.sel(taylor_param="sim_std").values)
            ax.scatter(np.arccos(corr), sim_std, s=25, marker="o",
                       color=colors[model], alpha=0.9, zorder=7)

        return floating_ax

    fig = plt.figure(figsize=figsize, constrained_layout=False)
    gs = fig.add_gridspec(nrows=4, ncols=2, width_ratios=[1.7, 1.7], wspace=0.00, hspace=0.40)

    letters = [f"{chr(97+i)})" for i in range(7)]  # a)..g)

    for i, region in enumerate(regions):
        row, col = divmod(i, 2)
        subspec = gs[row, col]

        da_ref = ds_reg_clim_ref[var].sel(region=region).assign_attrs(
            {"units": ds_reg_clim_ref[var].attrs.get("units", "")}
        )

        td_data = {}
        for m_info in sorted_models_map:
            model  = m_info["model"]
            member = m_info["member"]

            sim = reg_clim_cmip6[(model, member)][var].sel(region=region).assign_attrs(
                {"units": ds_reg_clim_ref[var].attrs.get("units", "")}
            )

            taylor_da = sdba.measures.taylordiagram(
                sim=sim, ref=da_ref, dim=("month",), normalize=True
            ).compute()
            td_data[model] = taylor_da

            EN_prime = np.sqrt(
                taylor_da.sel(taylor_param="ref_std").item()**2
                + taylor_da.sel(taylor_param="sim_std").item()**2
                - 2
                * taylor_da.sel(taylor_param="ref_std").item()
                * taylor_da.sel(taylor_param="sim_std").item()
                * taylor_da.sel(taylor_param="corr").item()
            )
            BN_abs = bias_abs[region][var][model]
            EN = np.sqrt(EN_prime**2 + BN_abs**2)

            rmses_total[region][var][model]    = float(EN)

        floating_ax = _taylordiagram_embedded(
            fig=fig,
            subspec=subspec,
            td_data=td_data,
            colors=model_clrs,
            basin_title=region.replace("_", " "),
        )

        # panel label
        floating_ax.text(-0.15, 1.17, letters[i], transform=floating_ax.transAxes,
                         ha="left", va="top", fontsize=14, fontweight="bold")
        
    ax_empty = fig.add_subplot(gs[3, 1])
    ax_empty.axis("off")

    handles = [
        Line2D([], [], marker="*", color="black", linestyle="None",
            markersize=13, label=ref_name),
        Line2D([], [], color="0.6", linestyle=":", linewidth=1.4, label=r"$E'_{\!N}$")
        ]
    handles += [
        Line2D([], [], color=model_clrs[m], alpha=1, linestyle='-', linewidth=8, label=m) 
        for m in models
    ] 

    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.91, 0.71),
        frameon=False,
        fontsize=15,
        ncol=1,
        handlelength=2.0,
    )

    fig.subplots_adjust(left=0.06, right=0.90, top=0.96, bottom=0.06)

    save_path = Path(save_dir).joinpath(ref_name.replace("/", "-"), f"{var}_taylor_multipanel_{ref_name.replace("/", "-")}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Taylor figure saved to {save_path}")

    return rmses_total


def plot_distributions(data, ref_name, basins, save_dir, p1_val=66, p2_val=90, ylabel=None, text=True):
    """ 
    Plot the distribution of E_N values for each basin as a box-and-whisker plot with overlaid points for each model. 
    """
    # data structure: data[region][variable][model] = value
    regions = [r for r in basins if r in data]
    variable = next(iter(data[regions[0]]))  # only one variable

    models = sorted({m for r in regions for m in data[r][variable].keys()})
    model_clrs = get_model_colours(models)

    n_regions = len(regions)
    x_positions = np.arange(1, n_regions + 1)

    fig, ax = plt.subplots(figsize=(max(10, 1.5 * n_regions + 3), 7))

    for xpos, region in zip(x_positions, regions):
        d = data[region][variable]               # dict: model -> value
        mod_names = list(d.keys())
        vals = np.asarray([d[m] for m in mod_names])

        # percentiles
        p1, p2 = np.percentile(vals, [p1_val, p2_val])
        # "box" up to p1
        box_width = 0.55
        ax.bar(xpos, p1, width=box_width, bottom=0,
               facecolor="none", edgecolor="black",
               linewidth=1.3, zorder=2)

        # "whisker" from p1 to p2 with cap
        ax.plot([xpos, xpos], [p1, p2], color="black", linewidth=1.3, zorder=2)
        cap = 0.18
        ax.plot([xpos - cap, xpos + cap], [p2, p2], color="black", linewidth=1.3, zorder=2)

        # add a dotted line for the median
        median_val = np.median(vals)
        ax.plot([xpos - box_width / 2, xpos + box_width / 2], [median_val, median_val], color="dimgrey", linestyle='--', linewidth=1.3, zorder=2)

        xj = np.full(len(vals), xpos)
        ax.scatter(xj, vals, s=30,
                   c=[model_clrs[m] for m in mod_names],
                   zorder=3)
        
        # print the models that are above p1 and p2, ordered by their value
        above_p1 = sorted([m for m, v in d.items() if v > p1], key=lambda m: d[m], reverse=True)
        if above_p1:
            print(f"In basin '{region}', models above {p1_val}th percentile ({p1:.1f}): " +
                ", ".join(f"{m} ({d[m]:.1f})" for m in above_p1))
        above_p2 = sorted([m for m, v in d.items() if v > p2], key=lambda m: d[m], reverse=True)
        if above_p2:    
            print(f"In basin '{region}', models above {p2_val}th percentile ({p2:.1f}): " +
                ", ".join(f"{m} ({d[m]:.1f})" for m in above_p2))
            

    # one shared x-axis for all regions
    ax.set_xlim(0.5, n_regions + 0.5)
    ax.set_xticks(x_positions)
    max_val = int(ax.get_ylim()[1])
    ax.set_yticks(np.arange(0, max_val + 0.1, 0.5))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    labels = []
    for r in regions:
        words = r.replace("_", " ").split()
        labels.append(words[0] if len(words) == 1 else f"{words[0]}\n{' '.join(words[1:])}")
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=16) 

    ax.spines["right"].set_visible(True)
    ax.spines["top"].set_visible(True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", color="gray", alpha=0.6, linewidth=0.7)

    # legend
    handles = [Line2D([], [], markersize=3, alpha=1, linestyle='-', linewidth=6, color=model_clrs[m], label=m) for m in models]
    fig.legend(handles=handles, loc="upper left",
            bbox_to_anchor=(0.84, 1),
            frameon=False, fontsize=10.5)
    
    if text:
        fig.text(0.5, -0.06,
                f"box: {p1_val}th percentile (likely); "
                f"whisker: {p2_val}th percentile (very likely)",
                ha="center", fontsize=10.5)

    fig.tight_layout(rect=[0, 0.03, 0.80, 1.0])

    save_path = Path(save_dir).joinpath(ref_name.replace("/", "-"), f"rmse_total_distributions_{ref_name.replace("/", "-")}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"\nDistribution plot saved to {save_path}")


### I/O ###
def get_data(ds, start, end, basins, land_regions):
    """
    Select the relevant time period and regions from the dataset, and return two DataArrays:
    - siconc_basin: siconc for the specified basins
    - tas_land_reg: tas_land for the specified land regions
    """
    ds = ds.sortby("time").sel(time=slice(start, end))

    regions_available = set(ds["region"].astype(str).values.tolist())
    basins = [r for r in basins if r in regions_available]
    land_regions  = [r for r in land_regions if r in regions_available]

    # rename the dimension after selecting
    siconc_basin = ds["siconc"].sel(region=basins).rename(region="basin")
    tas_land_reg = ds["tas_land"].sel(region=land_regions).rename(region="land")

    # keep coordinate labels
    siconc_basin = siconc_basin.assign_coords(basin=("basin", basins))
    tas_land_reg = tas_land_reg.assign_coords(land=("land", land_regions))
    return siconc_basin, tas_land_reg


### CORRELATION STATISTICS ###
def monthly_anoms(da):
    """ 
    Compute monthly anomalies relative to its climatology. 
    Input is a DataArray representing siconc or tas_land time series for a given basin or land region. 
    """
    clim_da = da.groupby("time.month") - da.groupby("time.month").mean("time") 
    return clim_da


def detrend_1d(da):
    """
    Linear detrend a 1D DataArray. Keeps coords/attrs; ignores NaNs.
    Input is a DataArray representing siconc or tas_land time series for a given basin or land region. 
    """
    # time axis as float from 0 to N-1
    x = np.arange(da.sizes["time"], dtype=float)

    # select non-NaN / finite points
    y = da.values.astype(float)
    mask = np.isfinite(y)
    if mask.sum() < 3:
        return da  # not enough data to fit

    # fit linear trend on finite points
    slope, intercept, r_value, p_value, std_err = stats.linregress(x[mask], y[mask])

    # build full trend array
    trend_line = np.full_like(y, np.nan, dtype=float)
    trend_line[mask] = slope * x[mask] + intercept

    out = da.copy()
    out.values = y - trend_line
    return out


def lag_corr(x, y, maxlag):
    """
    Compute lagged correlation between two 1D arrays x (siconc) and y (tas_land) for a given basin and land region.
    Output is lags (from -maxlag to +maxlag) and corresponding correlations.
    """
    n_time = x.size
    lags = np.arange(-maxlag, maxlag+1)
    r = np.full(lags.size, np.nan)  # correlations
    for i, lag in enumerate(lags):
        if lag < 0:
            x_overlap, y_overlap = x[-lag:], y[:n_time+lag]  # L negative, y leads x
        elif lag > 0:
            x_overlap, y_overlap = x[:n_time-lag], y[lag:]   # L positive, x leads y
        else:
            x_overlap, y_overlap = x, y
        if x_overlap.size >= 5:  # at least 5 overlapping points to compute correlation
            r[i] = np.corrcoef(x_overlap, y_overlap)[0, 1]  # [0, 1] is corr of x_overlap and y_overlap, same as [1, 0]
    return lags, r


def lag1_autocorr(a):
    """
    Lag-1 autocorrelation with NaNs dropped first.
    Output is a single float value.
    """
    s = pd.Series(a).dropna()
    if s.size < 3:
        return np.nan
    return s.autocorr(lag=1)


def find_neff(n, rho_x, rho_y):
    """ 
    Compute effective sample size Neff given sample size N and lag-1 autocorrelations rho_x and rho_y.
    """
    if not np.isfinite(rho_x) or not np.isfinite(rho_y): # if either autocorr is NaN, return 
        return np.nan
    return n * (1 - rho_x * rho_y) / (1 + rho_x * rho_y)


def p_from_r_neff(r, n_eff):
    """
    Compute p-value from correlation r and effective sample size n_eff using two-tailed Student's t-test.
    """
    if not np.isfinite(r) or not np.isfinite(n_eff) or n_eff <= 3:
        return np.nan
    t_val = r * np.sqrt((n_eff - 2) / (1 - r**2))
    # two-tailed Student's t-test (let the data decide the sign of corr)
    # n_eff - 2: estimating the slope and intercept use up 2 dof
    p_val = float(2 * stats.t.sf(np.abs(t_val), df=n_eff - 2)) 
    return p_val


def fisher_z(r):
    """
    Fisher's z-transform of correlation r.
    """
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def inv_fisher_z(z):
    """
    Inverse Fisher's z-transform.
    """
    return np.tanh(z)


def multimodel_r_by_fisher(r_vals, neff_vals, quantiles=(2.5, 97.5)):
    """
    Combine all model correlations at a single (basin, land, lag); shape of r_vals and neff_vals: (n_model,)
    Output is combined r_mm, r_lo_mm, r_hi_mm (95% CI) for that (basin, land, lag).
    """
    r_vals = np.asarray(r_vals, dtype=float)
    neff_vals = np.asarray(neff_vals, dtype=float)

    # mask of valid r and neff > 3
    mask = np.isfinite(r_vals) & np.isfinite(neff_vals) & (neff_vals > 3.0)
    if not mask.any():
        return np.nan, np.nan, np.nan
    
    r_valid = r_vals[mask]
    neff_valid = neff_vals[mask]

    # compute the Fisher z-transform of valid r's
    z = fisher_z(r_valid)

    # use inverse of the variance as weights; variance = 1/(n_eff - 3) and weights = (n_eff - 3)
    weights = neff_valid - 3.0
    weights = np.where(weights > 0, weights, 0)  # set negative weights to zero
    if np.nansum(weights) == 0:
        return np.nan, np.nan, np.nan
    
    # weighted mean in z space
    z_bar = np.nansum(z * weights) / np.nansum(weights) # nansum treats NaNs as zero

    # standard error in z space
    se_z = np.sqrt(1.0 / np.nansum(weights))

    # 95% confidence interval in z space
    z_lo = z_bar + stats.norm.ppf(quantiles[0] / 100) * se_z
    z_hi = z_bar + stats.norm.ppf(quantiles[1] / 100) * se_z

    # back-transform to r space per lag
    r_mm = inv_fisher_z(z_bar)
    r_lo_mm = inv_fisher_z(z_lo)
    r_hi_mm = inv_fisher_z(z_hi)

    return r_mm, r_lo_mm, r_hi_mm


### CORRELATION ANALYSIS ###
def preprocess_series(da, detrend=True):
    """
    Compute monthly anomalies and detrend a DataArray representing siconc or tas_land time series.
    """
    anom = monthly_anoms(da)
    label_dim = "basin" if "basin" in anom.dims else ("land" if "land" in anom.dims else None)
    # detrend each basin/land separately and recombine
    pieces = []
    for label in anom.coords[label_dim].values:
        pieces.append(detrend_1d(anom.sel({label_dim: label})))
    anom = xr.concat(pieces, dim=label_dim).assign_coords({label_dim: anom.coords[label_dim]})
    return anom


def per_model_lagcorr(siconc_an, tas_an, maxlag):
    """
    Compute correlation between siconc_an and tas_an for a given model, for all basin-land pairs and lags, and the corresponding p-values adjusted for Neff.
    """
    #  siconc_an: ('basin','time')
    #  tas_an:    ('land','time')
    basins = siconc_an.basin.values
    lands  = tas_an.land.values
    lags = np.arange(-maxlag, maxlag+1)

    # create corr_matrix, pval_matrix, neff_matrix with dimensions (basin, land, lag) filled with NaNs
    corr_matrix = np.full((len(basins), len(lands), lags.size), np.nan)
    pval_matrix = np.full_like(corr_matrix, np.nan, dtype=float)
    neff_matrix = np.full_like(corr_matrix, np.nan, dtype=float)

    for ib, b in enumerate(basins):
        x = siconc_an.sel(basin=b).values
        rho_x = lag1_autocorr(x)  # compute the lag-1 autocorr of siconc per basin

        for il, ld in enumerate(lands):
            y = tas_an.sel(land=ld).values
            rho_y = lag1_autocorr(y)  # compute the lag-1 autocorr of tas_land per land region

            # compute lagged correlation
            lags_array, corr_by_lag = lag_corr(x, y, maxlag=maxlag)
            corr_matrix[ib, il, :] = corr_by_lag

            series_length = x.size
            for lag_idx, lag_val in enumerate(lags_array):
                n = series_length - abs(lag_val)  # N is sample size and is reduced by lag, ex: L=+3 or L=-3 means 3 fewer overlapping points
                # for a each lag, compute Neff adjusted p-value of correlation 
                n_eff = find_neff(n, rho_x, rho_y)
                neff_matrix[ib, il, lag_idx] = n_eff
                pval_matrix[ib, il, lag_idx] = p_from_r_neff(corr_by_lag[lag_idx], n_eff)

    corr_da = xr.DataArray(
        corr_matrix, coords={"basin": basins, "land": lands, "lag": lags}, dims=("basin","land","lag")
    )
    pval_da = xr.DataArray(
        pval_matrix, coords={"basin": basins, "land": lands, "lag": lags}, dims=("basin","land","lag")
    )
    neff_da = xr.DataArray(
        neff_matrix, coords={"basin": basins, "land": lands, "lag": lags}, dims=("basin","land","lag")
    )
    return corr_da, pval_da, neff_da


def _fisher_combine_over_models(r_stack, neff_stack, lags, quantiles=(2.5, 97.5)):
    """
    Combine per-model correlations over models using Fisher-z method, for all (basin, land, lag).
    """
    comb_r = []
    comb_r_lo = []
    comb_r_hi = []
    for L in lags:
        rL = r_stack.sel(lag=L)         # (model, basin, land)
        neffL = neff_stack.sel(lag=L)   # (model, basin, land)

        def _combine(r_vals, neff_vals):
            # r_vals, neff_vals: (n_model,)
            r_mm, r_lo_mm, r_hi_mm = multimodel_r_by_fisher(r_vals, neff_vals, quantiles)
            return np.array([r_mm, r_lo_mm, r_hi_mm])
        
        # apply _combine function over non-core dims which are (basin, land)
        out = xr.apply_ufunc(
            _combine,
            rL, neffL,
            input_core_dims=[["model"], ["model"]], 
            output_core_dims=[["stat"]],  # stat: (r_mm, r_lo_mm, r_hi_mm) 
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        ) # out is (stat, basin, land)
        
        r_mm = out.isel(stat=0)
        r_lo_mm = out.isel(stat=1)
        r_hi_mm = out.isel(stat=2)

        comb_r.append(r_mm)       # list of (basin, land) DataArrays per lag
        comb_r_lo.append(r_lo_mm)
        comb_r_hi.append(r_hi_mm)
    
    r_comb_all = xr.concat(comb_r, dim="lag").assign_coords(lag=lags)
    r_lo_comb_all = xr.concat(comb_r_lo, dim="lag").assign_coords(lag=lags)
    r_hi_comb_all = xr.concat(comb_r_hi, dim="lag").assign_coords(lag=lags)

    return r_comb_all, r_lo_comb_all, r_hi_comb_all


def _choose_consensus_lag(r_comb_all_lags, primary_maxlag=6, auto_extend_if_boundary=True, extended_maxlag=12):
    """
    Choose consensus lag L* per (basin, land) from combined correlations over all models.
    """
    # select lags within ±PRIMARY_MAXLAG
    primary = r_comb_all_lags.sel(lag=r_comb_all_lags.lag.where(abs(r_comb_all_lags.lag)<=primary_maxlag, drop=True))
    # find lag of max abs correlation within primary window
    Lstar_index_primary = np.abs(primary).argmax("lag") 
    Lstar_primary = primary["lag"].isel(lag=Lstar_index_primary)
    at_boundary = np.isin(Lstar_primary, [-primary_maxlag, primary_maxlag])

    if auto_extend_if_boundary and bool(at_boundary.any()):
        print(f"Note: {int(at_boundary.sum())} basin/land pairs hit the ±{primary_maxlag} lag boundary; extending search to ±{extended_maxlag}.")
        # print the name of those pairs
        for b in r_comb_all_lags.basin.values:
            for l in r_comb_all_lags.land.values:
                basin_idx = list(r_comb_all_lags.basin.values).index(b)
                land_idx = list(r_comb_all_lags.land.values).index(l)
                if at_boundary[basin_idx, land_idx]:
                    lag_val = Lstar_primary.sel(basin=b, land=l).values
                    print(f"   - Pair {b} / {l}: L* = {lag_val}")
        extended = r_comb_all_lags.sel(lag=r_comb_all_lags.lag.where(abs(r_comb_all_lags.lag)<=extended_maxlag, drop=True))
        Lstar_index_extended = np.abs(extended).argmax("lag")
        Lstar_extended = extended["lag"].isel(lag=Lstar_index_extended)
        # if Lstar_primary is at boundary, use Lstar_extended; else keep Lstar_primary
        Lstar = xr.where(
            np.isin(Lstar_primary, [-primary_maxlag, primary_maxlag]), 
            Lstar_extended, Lstar_primary
        )
        # print the changes
        changes = (Lstar != Lstar_primary) & at_boundary
        # it's possible that some were at boundary but the extended search didn't change them
        if bool(changes.any()):
            print(f"Note: {int(changes.sum())} basin/land pairs changed lag choice after extension:")
            for b in r_comb_all_lags.basin.values:
                for l in r_comb_all_lags.land.values:
                    basin_idx = list(r_comb_all_lags.basin.values).index(b)
                    land_idx = list(r_comb_all_lags.land.values).index(l)
                    if changes[basin_idx, land_idx]:
                        lag_old = Lstar_primary.sel(basin=b, land=l).values
                        lag_new = Lstar_extended.sel(basin=b, land=l).values
                        print(f"   - Pair {b} / {l}: L* changed from {lag_old} to {lag_new}")
        else:
            print("Note: no basin/land pairs changed lag choice after extension.") 
    else:
        Lstar = Lstar_primary
        print(f"Note: no basin/land pairs hit the ±{primary_maxlag} lag boundary.")
    return Lstar


def aggregate_across_models(rs_list, ps_list, neff_list, primary_maxlag, auto_extend_if_boundary, extended_maxlag, p_threshold=0.05):
    """
    Aggregate per-model correlation results across models using Fisher-z method, choose consensus lag L*, and compute significance fraction.
    """
    basins = rs_list[0].basin.values
    lands  = rs_list[0].land.values
    lags   = rs_list[0].lag.values

    r_stack = xr.concat(rs_list, dim="model").assign_coords(model=np.arange(len(rs_list)))
    p_stack = xr.concat(ps_list, dim="model").assign_coords(model=np.arange(len(ps_list)))
    neff_stack = xr.concat(neff_list, dim="model").assign_coords(model=np.arange(len(neff_list)))

    r_comb_all, r_lo_comb_all, r_hi_comb_all = _fisher_combine_over_models(r_stack, neff_stack, lags, quantiles=(2.5, 97.5)) # (basin, land, lag)
    
    # choose consensus lag Lstar per (basin, land) and get r_star and CI at that lag
    Lstar = _choose_consensus_lag(r_comb_all, primary_maxlag=primary_maxlag, auto_extend_if_boundary=auto_extend_if_boundary, extended_maxlag=extended_maxlag) # (basin, land)
    r_star = r_comb_all.sel(lag=Lstar)
    
    r_lo = xr.zeros_like(r_star) * np.nan
    r_hi = xr.zeros_like(r_star) * np.nan

    agree   = xr.zeros_like(r_star) * np.nan
    sigfrac = xr.zeros_like(r_star) * np.nan
    print("\n")

    for ib, b in enumerate(basins):
        for il, land in enumerate(lands):
            Ls = int(Lstar.sel(basin=b, land=land).values)  # Lstar for this (basin, land)
            r_models = r_stack.sel(basin=b, land=land, lag=Ls).values
            p_models = p_stack.sel(basin=b, land=land, lag=Ls).values

            # compute 66% inter-model range for r_models at Lstar
            mask = np.isfinite(r_models)
            if mask.any():
                lo, hi = np.nanpercentile(r_models[mask], [17, 83])  # 66% inter-model range
                r_lo.loc[dict(basin=b, land=land)] = lo
                r_hi.loc[dict(basin=b, land=land)] = hi


            # determine the sign of r_star
            rstar_val = r_star.sel(basin=b, land=land).values
            sgn_rstar = np.sign(rstar_val) if np.isfinite(rstar_val) and rstar_val != 0 else 0.0

            # compute significant fraction
            mask = np.isfinite(r_models) # mask of non-NaN models
            if mask.any() and sgn_rstar != 0:

                n_valid = int(mask.sum())
                print(f"{b} / {land} at L*={Ls}: {n_valid} finite model correlations")

                # fraction of models with p<=p_threshold and same sign as r_star
                sigfrac.loc[dict(basin=b, land=land)] = np.mean((p_models[mask] <= p_threshold) &
                                                                 (np.sign(r_models[mask]) == sgn_rstar)) 
    return dict(
        r_by_lag=r_comb_all,
        lag_star=Lstar,
        r_star=r_star,
        sigfrac=sigfrac,
        r_ci_low=r_lo,
        r_ci_high=r_hi
    )


def compute_weights(r_star, sigfrac):
    """
    Compute normalized basin weights per land region based on |r*| x sigfrac.
    """
    corr_score = np.abs(r_star) * sigfrac # corr_score shape: (basin, land)
    weights = xr.zeros_like(corr_score) * np.nan  # same shape as corr_score
    for land in r_star.land.values:
        corr_score_per_land = corr_score.sel(land=land).values  # corr_score for all basins for this land region
        if not np.isfinite(corr_score_per_land).any() or np.nansum(corr_score_per_land) <= 0:
            # equal weights if all NaN or sum to zero
            weights_per_land = np.ones_like(corr_score_per_land) / len(corr_score_per_land)   
        else:
            weights_per_land = corr_score_per_land / np.nansum(corr_score_per_land)  # normalize the sum to 1
        weights.loc[dict(land=land)] = weights_per_land
    return weights


def convert_to_df(da, name):
    """
    Convert a DataArray to a DataFrame with specified column name for the data variable.
    """
    # drop scalar coords such as 'lag' so they don't become columns
    da2 = da.reset_coords(drop=True)
    df = da2.to_dataframe(name=name).reset_index()
    # if 'lag' is still a column (for r_star, agree, sigfrac), drop it
    if 'lag' in df.columns and name != 'lag_star':
        df = df.drop(columns=['lag'])
    return df


# CORRELATION FIGURES
def _load_summary(out_csv):
    df = pd.read_csv(out_csv)
    df["land"] = df["land"].astype(str)
    df["basin"] = df["basin"].astype(str)
    return df


def _order_basins(df_for_land, basins):
    # keep preferred order but only basins present
    present = [b for b in basins if b in df_for_land["basin"].unique()]
    # any extras go at the end
    extras = [b for b in df_for_land["basin"].unique() if b not in present]
    order = present + extras
    return order


def plot_rstar_ci_grouped(out_csv, basins, land_regions, savedir):
    """
    One-row multi-panel plot of r* with 95% CI by basin,
    one column per land region, annotated with lag*.
    """
    df = _load_summary(out_csv)

    lands = [l for l in land_regions if l in df["land"].unique()]
    n_lands = len(lands)

    # Global y-limits (same for all panels)
    global_ymin = np.nanmin(df["r_ci_low"])
    global_ymax = np.nanmax(df["r_ci_high"])
    pad = 0.02 * (global_ymax - global_ymin)
    global_ymin -= pad
    global_ymax += pad

    # 1 row, n_lands columns
    fig, axes = plt.subplots(
        1, n_lands,
        figsize=(18, 6),
        sharey=True,
        sharex=False,
    )
    if n_lands == 1:
        axes = [axes]  # make iterable

    panels = ["a)", "b)", "c)"]
    for ax, land in zip(axes, lands):
        d = df[df["land"] == land].copy()
        if d.empty:
            continue

        # Consistent basin order
        order = _order_basins(d, basins)
        d["basin"] = pd.Categorical(d["basin"], order)
        d = d.sort_values("basin")

        y = d["r_star"].values
        yerr = np.vstack([y - d["r_ci_low"].values,
                          d["r_ci_high"].values - y])
        x_pos = np.arange(len(d))

        ax.errorbar(x_pos, y, yerr=yerr, fmt="o", color="tab:blue", capsize=4)
        ax.axhline(0, linestyle="--", color="k", linewidth=1)
        ax.set_ylim(global_ymin, global_ymax)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(d["basin"], rotation=45, ha="right")
        ax.margins(x=0.1)
        ax.grid(axis="y", linestyle=":", color="gray", alpha=0.6, linewidth=0.7)

        ax.set_title(land, fontsize=13, pad=15)
        for i, lag_star in enumerate(d["lag_star"]):
            ax.text(
                x_pos[i], y[i],
                f"L*={lag_star}",
                ha="center", va="bottom", fontsize=9.5
            )
            print(f"Land: {land}, Basin: {d['basin'].values[i]}, r*: {y[i]:.2f}, L*: {lag_star}")
        ax.grid(axis='y', linestyle=':', color='gray', linewidth=0.7)
        ax.set_ylim(-0.50, 0.05)
        panel = panels[lands.index(land)] if lands.index(land) < len(panels) else ""
        ax.text(
            -0.05, 1.09, panel,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=13, fontweight="bold"
        )

    axes[0].set_ylabel("Multi-model correlation r* at L*", fontsize=11)

    fig.subplots_adjust(
        left=0.06,   # less left margin
        right=0.99,  # less right margin
        bottom=0.28, # room for x-labels
        top=0.90,
        wspace=0.15  # smaller = less space between subplots
    )

    path = Path(f"{savedir}/rstar_ci_by_land.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.show()



def plot_weights_grouped(out_csv, basins, land_regions, clr_map, savedir):
    """
    Grouped bar plot: for each land region (grouped on x), show bars for each basin.
    X axis: 3 groups (one per land), each with bars for basins.
    Land name above each group, basin names on x-axis below each bar.
    """
    df = _load_summary(out_csv)
    lands = [l for l in land_regions if l in df["land"].unique()]
    basins = [b for b in basins if b in df["basin"].unique()]
    n_lands = len(lands)
    n_basins = len(basins)

    # slightly tighter spacing between land groups
    group_width = n_basins + 1.8

    x = []
    labels = []
    for i, land in enumerate(lands):
        for j, basin in enumerate(basins):
            x.append(i * group_width + j)
            labels.append(basin)
    x = np.array(x)

    heights = []
    for land in lands:
        d = df[df["land"] == land].set_index("basin").reindex(basins)
        heights.extend(d["weight"].values)
    heights = np.array(heights)

    bar_colors = []
    for land in lands:
        for basin in basins:
            bar_colors.append(clr_map.get(basin, "gray"))

    fig, ax = plt.subplots(figsize=(13, 5.5))

    ax.bar(x, heights, width=1.0, color=bar_colors)

    pad = 1.5
    ax.set_xlim(x.min() - pad, x.max() + pad)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Weight (sums to 1 within land region)", fontsize=10)
    ax.set_ylim(0, 0.4)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", linestyle=":", color="gray", alpha=0.6, linewidth=0.7)

    # make borders visible 
    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)

    # land names above each group
    y_text = 0.405
    for i, land in enumerate(lands):
        xpos = i * group_width + (n_basins - 1) / 2
        ax.text(xpos, y_text, land, ha="center", va="bottom", fontsize=12)

    # reduce extra empty space
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.88)

    path = Path(f"{savedir}/weights_by_land.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.show()


def plot_sigfrac_grouped(out_csv, basins, land_regions, clr_map, savedir):
    """
    Grouped bar plot: for each land region (grouped on x), show bars for each basin.
    X axis: 3 groups (one per land), each with bars for basins.
    Land name above each group, basin names on x-axis below each bar.
    """
    df = _load_summary(out_csv)
    lands = [l for l in land_regions if l in df["land"].unique()]
    basins = [b for b in basins if b in df["basin"].unique()]
    n_lands = len(lands)
    n_basins = len(basins)

    # slightly tighter spacing between land groups
    group_width = n_basins + 1.8

    x = []
    labels = []
    for i, land in enumerate(lands):
        for j, basin in enumerate(basins):
            x.append(i * group_width + j)
            labels.append(basin)
    x = np.array(x)

    # Gather bar heights
    heights = []
    for land in lands:
        d = df[df["land"] == land].set_index("basin").reindex(basins)
        agreement = d["sigfrac"].values
        heights.extend(agreement)

        agreement = [round(float(a), 2) for a in agreement]
        for b, a in zip(basins, agreement):
            print(f"{land} - {b}: agreement = {a}")

    heights = np.array(heights)

    bar_colors = []
    for land in lands:
        for basin in basins:
            bar_colors.append(clr_map.get(basin, "gray"))

    fig, ax = plt.subplots(figsize=(13, 5.5))

    ax.bar(x, heights, width=1.0, color=bar_colors)

    pad = 1.5
    ax.set_xlim(x.min() - pad, x.max() + pad)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Significance fraction (0–1)", fontsize=10)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", linestyle=":", color="gray", alpha=0.6, linewidth=0.7)

    # make borders visible
    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)

    # Land names above each group
    y_text = 1.02
    for i, land in enumerate(lands):
        xpos = i * group_width + (n_basins - 1) / 2
        ax.text(xpos, y_text, land, ha="center", va="bottom", fontsize=12)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.88)

    path = Path(f"{savedir}/sigfrac_by_land.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.show()


def plot_r_vs_lag(out_csv, r_by_lag_ds, basin, land, savedir):
    """ Line plot of combined r vs lag for a given (basin, land) pair, with lag* and r* annotated. """
    ds = xr.open_dataset(r_by_lag_ds)
    if "r_combined_by_lag" not in ds:
        raise KeyError("Variable 'r_combined_by_lag' not found in NetCDF.")
    # pull the summary row to get lag_star and r_star for annotation
    df = _load_summary(out_csv)
    row = df[(df["basin"] == basin) & (df["land"] == land)]
    lag_star = None
    r_star = None
    if not row.empty:
        lag_star = int(row["lag_star"].values[0])
        r_star = float(row["r_star"].values[0])

    sub = ds["r_combined_by_lag"].sel(basin=basin, land=land)
    if sub.sizes.get("lag", 0) == 0:
        raise ValueError(f"No curve for ({basin}, {land}) in {r_by_lag_ds}")

    lags = sub["lag"].values
    vals = sub.values

    plt.figure(figsize=(7.5, 4.0))
    plt.plot(lags, vals, color="tab:blue")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Lag (months)  [positive = siconc leads tas-land]", fontsize=10)
    plt.ylabel("Combined r by lag", fontsize=10)
    title = f"r vs lag: {basin} → {land}"
    if lag_star is not None and r_star is not None:
        plt.axvline(lag_star, linestyle=":")
        plt.title(f"{title} (lag*={lag_star}, r*={r_star:.3f})", fontsize=11)
    else:
        plt.title(title, fontsize=11)
    plt.tight_layout()

    safe = f"{basin}_{land}".replace(" ", "_")
    path = Path(f"{savedir}/{safe}_r_vs_lag.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.show()


# WEIGHTED RMSE CALCULATIONS
def load_weights(path):
    w = pd.read_csv(path, usecols=["basin", "land", "weight"]).copy()
    w["weight"] = pd.to_numeric(w["weight"], errors="coerce")

    # sum weights across basins within each land region
    w = w.groupby(["land", "basin"], as_index=False)["weight"].sum()

    # normalize to 1 within each land region
    w["weight"] = w.groupby("land")["weight"].transform(lambda s: s / s.sum())
    return w


def load_EN_wide_to_long(path, basins, variable="siconc"):
    dfw = pd.read_csv(path)
    dfw = dfw.rename(columns={"Region": "basin", "Variable": "variable"})

    id_vars = [c for c in ["basin", "variable"] if c in dfw.columns]
    value_vars = [c for c in dfw.columns if c not in id_vars]

    dfl = dfw.melt(
        id_vars=id_vars,
        value_vars=value_vars,
        var_name="GCM",
        value_name="EN",
    )

    if "variable" in dfl.columns and variable is not None:
        dfl = dfl[dfl["variable"].astype(str).str.lower() == variable.lower()].copy()
        dfl = dfl.drop(columns="variable")

    dfl = dfl[dfl["basin"].isin(basins)].copy()
    dfl["EN"] = pd.to_numeric(dfl["EN"], errors="coerce")
    dfl = dfl.dropna(subset=["EN"])
    return dfl


def build_model_tables(
    dfl,
    weights,
    ref_name,
    lands,
    save_dir,
    q_levels=(0.66, 0.90),
    floor_quantile=0.25,
):
    """
    q_levels options:
        (0.66, 0.90)  -> both
        (0.66,)       -> only 66
        (0.90,)       -> only 90
        ()            -> no exceedance metrics, Mean E′N only
    """

    def qname(q):
        return str(int(round(q * 100)))

    # basin thresholds
    if q_levels:
        qtab = (
            dfl.groupby("basin")["EN"]
            .quantile(q_levels)
            .unstack(level=1)
            .rename(columns={q: f"q{qname(q)}" for q in q_levels})
            .reset_index()
        )
    else:
        qtab = dfl[["basin"]].drop_duplicates().reset_index(drop=True)

    # optional absolute floors
    floors = {}
    if q_levels and floor_quantile is not None:
        for q in q_levels:
            col = f"q{qname(q)}"
            floors[col] = qtab[col].quantile(floor_quantile)
    else:
        print("No floors applied since q_levels is empty or floor_quantile is None.")

    if floors:
        print("Absolute floors: " + ", ".join(f"{k}={v:.3f}" for k, v in floors.items()))

    all_tables = []

    for land in lands:
        wL = weights.loc[weights["land"] == land, ["basin", "weight"]].merge(
            qtab, on="basin", how="left"
        )

        dm_all = dfl.merge(wL, on="basin", how="inner")

        rows = []
        for gcm, dm in dm_all.groupby("GCM", sort=True):
            dm = dm.dropna(subset=["EN", "weight"])
            if dm.empty:
                continue

            w = dm["weight"].to_numpy(dtype=float)
            if w.sum() <= 0:
                continue
            w = w / w.sum()

            e = dm["EN"].to_numpy(dtype=float)

            row = {"GCM": gcm, "Mean E′N": np.sum(w * e)}

            for q in q_levels:
                qcol = f"q{qname(q)}"
                scol = f"siconc-{qname(q)}"
                thresh = dm[qcol].to_numpy(dtype=float)
                floor = floors.get(qcol, -np.inf)
                row[scol] = np.sum(w * ((e >= thresh) & (e >= floor)))

            rows.append(row)

        out = pd.DataFrame(rows)

        sort_cols = ["Mean E′N"] + [f"siconc-{qname(q)}" for q in sorted(q_levels, reverse=True)]
        if sort_cols:
            out = out.sort_values(by=sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)

        out_organized = out.copy()
        for col in out_organized.columns:
            if col != "GCM":
                out_organized[col] = out_organized[col].round(2)

        out_csv = save_dir.joinpath(ref_name.replace("/", "-"), f"model_table_{land.replace(' ', '_')}_{ref_name.replace("/", "-")}.csv")
        out_organized.to_csv(out_csv, index=False)
        print(f"Wrote {out_csv} ({len(out_organized)} models)")

        out_organized.insert(0, "Land", land)
        all_tables.append(out_organized)

    allout = pd.concat(all_tables, ignore_index=True)
    out_all = save_dir.joinpath(ref_name.replace("/", "-"), f"model_tables_all_lands_{ref_name.replace("/", "-")}.csv")
    out_all.parent.mkdir(parents=True, exist_ok=True)
    allout.to_csv(out_all, index=False)
    print(f"Wrote {out_all}")

    return allout


def define_limits(df, metrics, alpha):
    """
    Compute exclusion limits for the metrics in the dataframe.
    """
    limits = {}
    for metric in metrics:
        if metric in df.columns:
            vals = pd.to_numeric(df[metric], errors="coerce").dropna().values
            if len(vals) > 0:
                limits[metric] = np.mean(vals) * alpha 
    return limits


def plot_weighted_rmse(
    dfs,
    metrics,
    limits_list,
    ref_name,
    regions,
    save_dir,
    q_levels=(0.66, 0.90),
    tcr_range=[1.4, 2.2]
):
    """
    Plot tables of weighted RMSE metrics for each model, grouped by land region, with colour coding and hatching for exceedances.    
    """

    def qlabel(q):
        # allows q = 0.66 or 66
        q = float(q)
        return str(int(round(q * 100))) if q <= 1 else str(int(round(q)))

    if isinstance(q_levels, (int, float)):
        q_levels = (q_levels,)
    q_levels = tuple(q_levels)

    assert len(dfs) == len(limits_list) == len(regions) == 3, "Expected exactly 3 regions."

    fig = plt.figure(figsize=(20, 20))
    gs = fig.add_gridspec(2, 2, wspace=0.18, hspace=0.13)

    ax_list = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
    ]
    ax_cb_panel = fig.add_subplot(gs[1, 1])

    labels = ["a)", "b)", "c)"]
    cmap = plt.get_cmap("RdYlGn_r")
    alpha_fill = 0.90

    # Only keep siconc columns that are actually present
    cb_cols = [f"siconc-{qlabel(q)}" for q in q_levels]
    cb_cols = [c for c in cb_cols if all(c in df.columns for df in dfs)]

    # Build dynamic column titles
    col_titles_map = {
        "GCM": r"$\mathbf{GCM}$",
        "Mean E′N": r"$\mathbf{\overline{E'_{\!N}}_{\!w}}$",
        "TCR": r"$\mathbf{TCR}$",
    }
    for q in q_levels:
        col_titles_map[f"siconc-{qlabel(q)}"] = rf"$\mathbf{{W_{{{qlabel(q)}}}}}$"

    # Shared normalization for all columns
    norm_cb = Normalize(vmin=0.0, vmax=1.0)

    keep_by_region = {}
    common_keep = None

    for ax, df, limits, region, lab in zip(ax_list, dfs, limits_list, regions, labels):
        ax.axis("off")

        # keep only titles for columns that actually exist
        col_titles = [col_titles_map.get(col, col) for col in df.columns]

        table = ax.table(
            cellText=df.values,
            rowLabels=df.index,
            colLabels=col_titles,
            cellLoc="center",
            loc="center",
            bbox=[0.0, 0.0, 1.0, 1.0],
        )

        col_map = {col: df.columns.get_loc(col) for col in df.columns}
        numeric_cols = [col for col in df.columns if df[col].dtype.kind in "fi"]

        # Colour only existing siconc columns + TCR
        for col in numeric_cols:
            for i, v in enumerate(df[col]):
                if col in cb_cols:
                    rgba = cmap(norm_cb(v))
                    table[(i + 1, col_map[col])].set_facecolor((*rgba[:3], alpha_fill))
                elif col == "TCR":
                    if v < tcr_range[0] or v > tcr_range[1]:
                        table[(i + 1, col_map[col])].set_facecolor("darkgray")
                    else:
                        table[(i + 1, col_map[col])].set_facecolor("lightcyan")

        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 1.60)

        # Bold header row
        for j in range(len(df.columns)):
            table[(0, j)].set_text_props(weight="bold")

        # Increase row heights
        for (r, c), cell in table.get_celld().items():
            cell.set_height(cell.get_height() * 1.40)

        # Determine excluded models
        fail = pd.Series(False, index=df.index)
        for m in metrics:
            if m in df.columns and m in limits:
                fail |= (df[m] > limits[m])
        drop = set(df.loc[fail, "GCM"].tolist())
        keep = set(df["GCM"].tolist()) - drop
        percent_kept = len(keep) / len(df) * 100

        print(f"{region} - dropping {len(drop)} models: {', '.join(drop)}")
        print(f"{region} - keeping {len(keep)} models: {', '.join(keep)}")
        print(f"{region} - percentage kept: {percent_kept:.1f}%")
        print("\n")

        keep_by_region[region] = keep
        common_keep = keep if common_keep is None else common_keep.intersection(keep)

        # Hatch only failed criteria cells
        for idx, row in df.iterrows():
            if row["GCM"] in drop:
                for col in numeric_cols:
                    if col in limits and row[col] > limits[col]:
                        r = df.index.get_loc(idx) + 1
                        c = col_map[col]
                        table[(r, c)].set_hatch("/")
                        table[(r, c)].set_edgecolor("black")

        widths = {col: 0.16 for col in df.columns}
        if "GCM" in widths:
            widths["GCM"] = 0.25

        for col in df.columns:
            for r in range(df.shape[0] + 1):
                table[(r, col_map[col])].set_width(widths[col])

        ax.set_title(region, fontsize=13, weight="bold", pad=14)
        ax.text(-0.08, 1.05, lab, transform=ax.transAxes, fontsize=14,
                weight="bold", va="top")

    # print common kept models across all 3 regions
    common_keep = sorted(common_keep) if common_keep is not None else []
    print(f"Models kept in common ({len(common_keep)}): {', '.join(common_keep)}")

    # colorbar only if at least one siconc column is present
    ax_cb_panel.axis("off")
    if cb_cols:
        cbax = ax_cb_panel.inset_axes([0.18, 0.18, 0.05, 0.70])

        sm = plt.cm.ScalarMappable(norm=norm_cb, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbax, orientation="vertical")
        cbar.set_ticks(np.arange(0.0, 1.01, 0.2))
        cbar.ax.tick_params(labelsize=11)

        if len(cb_cols) == 1:
            cbar.set_label(
                rf"W$_{{{cb_cols[0].split('-')[-1]}}}$ (coupling-weighted exceedance; 0—1)",
                rotation=90, labelpad=12, fontsize=12.5
            )
        else:
            cbar.set_label(
                r"W (coupling-weighted exceedance; 0—1)",
                rotation=90, labelpad=12, fontsize=12.5
            )

    out_path = save_dir.joinpath(ref_name.replace("/", "-"), f"filtering_{ref_name.replace("/", "-")}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.show()

    return keep_by_region, common_keep


# FUTURE WARMING - IMPACT OF FILTERING
def _future_change(ds, model, past_periods, start_fut, end_fut, temp_group, land_region):
    """ Compute FUTURE - PAST for tas_land for a given seasonal- or annual-mean, return a single scalar per model """ 
    start_past, end_past = past_periods[model]

    ds_past = make_clim(ds, start_past, end_past)
    ds_fut = make_clim(ds, start_fut, end_fut)
    da_change = (ds_fut - ds_past)["tas_land"].sel(region=land_region)

    if temp_group == "annual":
        return float(da_change.mean("month").values)

    months = seasons_to_months[temp_group]
    return float(da_change.sel(month=da_change["month"].isin(months)).mean("month").values)


def _collect_values(files, past_periods, start_fut, end_fut, temp_group, land_region):
    values = []
    for model, path in files:
        ds = xr.open_dataset(path, chunks={})
        try:
            val = _future_change(
                ds=ds,
                model=model,
                past_periods=past_periods,
                start_fut=start_fut,
                end_fut=end_fut,
                temp_group=temp_group,
                land_region=land_region,
            )
            values.append(val)
        finally:
            ds.close()
    return values


def build_value_dict(files_by_land, past_periods, start_fut, end_fut, temp_group):
    """Build nested dict: land -> filter label -> list of future changes for models in that group"""
    out = {}
    for land, groups in files_by_land.items():
        out[land] = {
            label: _collect_values(
                files=files,
                past_periods=past_periods,
                start_fut=start_fut,
                end_fut=end_fut,
                temp_group=temp_group,
                land_region=land,
            )
            for label, files in groups.items()
        }
    return out 


def _custom_boxplot(ax, data, box_range, whisker_range, **kwargs):
    box_stats = []
    for d in data:
        stats = {
            'med': np.median(d),
            'q1': np.percentile(d, box_range[0]),
            'q3': np.percentile(d, box_range[1]),
            'whislo': np.percentile(d, whisker_range[0]),
            'whishi': np.percentile(d, whisker_range[1]),
            'fliers': []
        }
        box_stats.append(stats)
    return ax.bxp(box_stats, **kwargs)


def boxplot_warming_ranges(data_dict, ref_name, temp_group, ylim_map, box_range, whisker_range, filter_clr_map, save_dir):
    """
    Projected seasonal-/annual-mean tas-land change in 2071-2100 under SSP3-7.0.
    Changes are computed relative to the model-specific reference period corresponding to 0.88 °C global warming.
    """

    filters = list(filter_clr_map.keys())
    xlabels = {
        "Unfiltered": "Unfiltered",
        "Performance filtered": "Performance\nfiltered",
        "TCR-likely": "TCR-likely",
        "Perf. filtered + TCR-likely": "Perf. filtered +\nTCR-likely",
    }

    if temp_group == "seasonal":
        fig, axes = plt.subplots(4, 3, figsize=(23, 21))
        seasons = ["DJF", "MAM", "JJA", "SON"]
        regions = list(data_dict[seasons[0]].keys())
        letters = list(string.ascii_lowercase)

        for r, season in enumerate(seasons):
            for c, region in enumerate(regions):
                ax = axes[r, c]
                box_data = [data_dict[season][region][f] for f in filters]

                bp = _custom_boxplot(
                    ax,
                    box_data,
                    box_range=box_range, 
                    whisker_range=whisker_range,
                    widths=0.6,
                    patch_artist=True,
                    showfliers=False,
                    medianprops=dict(lw=2),
                    whiskerprops=dict(lw=1.5),
                    capprops=dict(lw=1.5),
                )

                for j, box in enumerate(bp["boxes"]):
                    f = filters[j]
                    col = filter_clr_map[f]
                    box.set_facecolor(col)
                    box.set_alpha(0.5)
                    box.set_edgecolor(col)
                    bp["medians"][j].set_color(col)
                    for whisker in [bp["whiskers"][2*j], bp["whiskers"][2*j+1]]:
                        whisker.set_color(col)
                    for cap in [bp["caps"][2*j], bp["caps"][2*j+1]]:
                        cap.set_color(col)

                for label, vals in zip(filters, box_data):
                    med = np.median(vals)
                    lo = np.percentile(vals, box_range[0])
                    hi = np.percentile(vals, box_range[1])
                    print(f"{season} | {region} - {label} likely range and median: {med:.1f} ({lo:.1f} - {hi:.1f}) °C")

                panel_idx = r * len(regions) + c
                ax.text(
                    -0.06, 1.05, f"{letters[panel_idx]})",
                    transform=ax.transAxes,
                    ha="left", va="bottom",
                    fontsize=15, fontweight="bold"
                )

                ax.set_title(region, fontsize=15, pad=15)

                ymin, ymax = ylim_map[season]
                tick_interval = 2 if (ymax - ymin) > 10 else 1

                ax.set_ylim(ymin, ymax)
                ax.set_yticks(np.arange(ymin, ymax + 0.1, tick_interval))

                if c == 0:
                    ax.text(
                        -0.18, 0.5, season,
                        transform=ax.transAxes,
                        rotation=90,
                        ha="center", va="center",
                        fontsize=16, fontweight="bold"
                    )
                    ax.set_ylabel("Δ tas-land (°C)", fontsize=14, labelpad=10)
                    ax.tick_params(axis="y", labelsize=11)
                else:
                    ax.tick_params(axis="y", labelleft=False)

                ax.set_xticklabels([xlabels[f] for f in filters], fontsize=14, rotation=0, ha="center")
                ax.grid(True, linestyle="--", linewidth=0.5, axis="y")
                for spine in ax.spines.values():
                    spine.set_visible(True)

        plt.tight_layout()
        plt.subplots_adjust(wspace=0.14, hspace=0.38, bottom=0.05, left=0.06)

    elif temp_group == "annual":
        fig, axes = plt.subplots(1, 3, figsize=(23, 7), sharey=True)
        regions = list(data_dict.keys())

        for i, region in enumerate(regions):
            ax = axes[i]
            box_data = [data_dict[region][f] for f in filters]

            bp = _custom_boxplot(
                ax,
                box_data,
                box_range=box_range, 
                whisker_range=whisker_range,
                widths=0.6,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(lw=2),
                whiskerprops=dict(lw=1.5),
                capprops=dict(lw=1.5),
            )

            for j, box in enumerate(bp["boxes"]):
                f = filters[j]
                col = filter_clr_map[f]
                box.set_facecolor(col)
                box.set_alpha(0.5)
                box.set_edgecolor(col)
                bp["medians"][j].set_color(col)
                for whisker in [bp["whiskers"][2*j], bp["whiskers"][2*j+1]]:
                    whisker.set_color(col)
                for cap in [bp["caps"][2*j], bp["caps"][2*j+1]]:
                    cap.set_color(col)

            for label, vals in zip(filters, box_data):
                med = np.median(vals)
                lo = np.percentile(vals, box_range[0])
                hi = np.percentile(vals, box_range[1])
                print(f"{region} - {label} likely range and median: {med:.1f} ({lo:.1f} - {hi:.1f}) °C")

            ax.text(
                -0.05, 1.09, ["a)", "b)", "c)"][i],
                transform=ax.transAxes,
                ha="left", va="top",
                fontsize=15, fontweight="bold"
            )

            ax.set_xticklabels([xlabels[f] for f in filters], fontsize=14, rotation=0, ha="center")
            ax.set_title(region, fontsize=16, pad=20)

            if i == 0:
                ax.set_ylabel("Δ tas-land (°C)", fontsize=14)

            ymin, ymax = ylim_map["annual"]
            ax.set_ylim(ymin, ymax)
            ax.set_yticks(np.arange(ymin, ymax + 0.1, 1))
            ax.tick_params(axis="y", labelsize=11)
            ax.grid(True, linestyle="--", linewidth=0.5, axis="y")

            for spine in ax.spines.values():
                spine.set_visible(True)

        plt.suptitle(
            "Projected range of annual tas-land change in 2071-2100 under SSP3-7.0",
            fontsize=13, y=1.03,
        )
        plt.tight_layout()
        plt.subplots_adjust(wspace=0.14, bottom=0.10)

    save_path = save_dir.joinpath(ref_name.replace("/", "-"), f"{temp_group}_future_warming_{ref_name.replace("/", "-")}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"\nBoxplot saved to {save_path}")
    plt.show()