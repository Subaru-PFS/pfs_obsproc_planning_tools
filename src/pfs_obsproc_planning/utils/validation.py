#!/usr/bin/env python3
"""Validation utilities for PFS designs.

This module verifies PfsDesign outputs, checks for problematic guide stars
and bright sources, computes InR/El at observation times, and generates
an HTML validation report and per-design FoV plots.

Refactored for clarity: helper functions were added to simplify the
flow and make individual checks easier to test.
"""

# validation.py : Subaru Fiber Allocation software

import os

# The script to make a figure to check pfsDesign
import sys
import warnings
from dataclasses import make_dataclass
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body
from astropy.table import Table
from astropy.time import Time
from loguru import logger
from mpl_toolkits.mplot3d import Axes3D

# from pfs.drp.stella.readLineList import ReadLineListTask,  ReadLineListConfig
# from pfs.drp.stella import DetectorMap
# import lsst.daf.persistence as dafPersist
from pfs.datamodel.pfsConfig import FiberStatus, PfsDesign
from pfs.utils.coordinates.CoordTransp import ag_pixel_to_pfimm
from pfs.utils.coordinates.DistortionCoefficients import radec_to_subaru
from pfs.utils.fiberids import FiberIds
from pfs_design_tool import reconfigure_fibers_ppp as sfa

from astropy.utils.iers import conf
conf.auto_max_age = None

# sys.path.append("/work/moritani/codes/obstools/")
from . import plot_pfsDesign as pldes

warnings.filterwarnings("ignore")

SUBARU_LOCATION = EarthLocation(
    lat=19.825556 * u.deg,
    lon=-155.476111 * u.deg,
    height=4139 * u.m,
)


# from importlib import reload

# reload(pldes)


def njy_mag(j):
    """Convert flux `j` (in arbitrary units) to an approximate magnitude.

    The original behaviour uses 23.9 - 2.5*log10(j/1e3) when j>0 and NaN otherwise.
    """
    if j > 0:
        return 23.9 - 2.5 * np.log10(j / 1e3)
    else:
        return np.nan


def calc_inr(df, obstime):
    """Compute azimuth, instrument rotator angle, and elevation at `obstime`.

    Tries to use 'ppc_ra/dec/pa' columns first (when present), otherwise
    falls back to 'ra_center/dec_center/pa_center'. Returns (az, inr, el).
    """
    try:
        az, el, inr = radec_to_subaru(
            df["ppc_ra"],
            df["ppc_dec"],
            df["ppc_pa"],
            obstime,
            2016.0,
            0.0,
            0.0,
            1.0e-7,
        )
    except KeyError:
        az, el, inr = radec_to_subaru(
            df["ra_center"],
            df["dec_center"],
            df["pa_center"],
            obstime,
            2016.0,
            0.0,
            0.0,
            1.0e-7,
        )
    except ValueError as e:
        logger.warning(f"Error in calculating InR: {e}")
        az = np.nan
        inr = np.nan
        el = np.nan
    
    # change to PFS con
    az = (az % 360.0) - 180.0
    return az, inr, el


def save_visibility_plot(summary_csv_path, output_path, selected_date=None):
    """Save a visibility plot PNG for the selected date and return the path.

    The figure combines elevation/InR visibility with a polar azimuth/elevation
    slew chart. Moon-separation labels remain on the visibility panel.
    """
    df_vis = pd.read_csv(summary_csv_path)
    if df_vis.empty:
        return None

    df_vis["observation_time"] = pd.to_datetime(df_vis["observation_time"], utc=True)
    df_vis["observation_date_in_hst"] = (
        pd.to_datetime(df_vis["observation_date_in_hst"])
        .dt.tz_localize("Pacific/Honolulu")
    )
    df_vis["observation_time_stop"] = df_vis["observation_time"] + pd.to_timedelta(
        1260, unit="s"
    )
    df_vis = df_vis.sort_values("observation_time").reset_index(drop=True)

    # selected_date is determined from data by default (HST date of first observation)
    if selected_date is None:
        selected_date = (
            df_vis["observation_date_in_hst"]
            .dt.date.iloc[0]
        )

    hst_start = pd.Timestamp(selected_date).tz_localize("Pacific/Honolulu") + pd.Timedelta(hours=19)
    hst_stop = pd.Timestamp(selected_date).tz_localize("Pacific/Honolulu") + pd.Timedelta(
        days=1, hours=5, minutes=30
    )
    sample_start = hst_start.tz_convert("UTC")
    sample_stop = hst_stop.tz_convert("UTC")
    sample_times = pd.date_range(sample_start, sample_stop, freq="5min", tz="UTC")
    sample_times_hst = sample_times.tz_convert("Pacific/Honolulu")
    astropy_times = Time(sample_times.to_pydatetime())
    altaz_frame = AltAz(obstime=astropy_times, location=SUBARU_LOCATION)
    moon_altaz = get_body(
        "moon", astropy_times, location=SUBARU_LOCATION
    ).transform_to(altaz_frame)
    moon_altitude = moon_altaz.alt.deg

    fig = plt.figure(figsize=(13, 6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.25)
    ax_el = fig.add_subplot(grid[0, 0])
    ax_slew = fig.add_subplot(grid[0, 1], projection="polar")
    ax_aux = ax_el.twinx()
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(df_vis), 2)))
    ax_el.axhspan(32, 75, color="gold", alpha=0.12, zorder=0)

    for idx, row in df_vis.iterrows():
        observation_order = idx + 1
        color = colors[idx % len(colors)]
        azimuths = []
        elevations = []
        inrs = []

        for obstime in sample_times:
            az, inr, el = calc_inr(row, obstime.to_pydatetime())
            azimuths.append(az)
            elevations.append(el)
            inrs.append(inr)

        azimuths = np.asarray(azimuths, dtype=float)
        elevations = np.asarray(elevations, dtype=float)
        inrs = np.asarray(inrs, dtype=float)

        target = SkyCoord(row["ra_center"] * u.deg, row["dec_center"] * u.deg)
        target_altaz = target.transform_to(altaz_frame)
        moon_separation = target_altaz.separation(moon_altaz).deg

        label = str(row["pointing"])
        ax_el.plot(sample_times_hst, elevations, color=color, linewidth=1.0, alpha=0.5)
        ax_aux.plot(
            sample_times_hst,
            inrs,
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.5,
        )

        scheduled_mask = (
            (sample_times >= row["observation_time"])
            & (sample_times <= row["observation_time_stop"])
        )
        ax_el.plot(
            sample_times_hst[scheduled_mask],
            elevations[scheduled_mask],
            color=color,
            linewidth=3.0,
        )

        if np.any(scheduled_mask):
            scheduled_indices = np.flatnonzero(scheduled_mask)
            mid_idx = scheduled_indices[len(scheduled_indices) // 2]
            ax_el.annotate(
                f"{np.min(moon_separation[scheduled_mask]):.0f}°",
                (sample_times_hst[mid_idx], elevations[mid_idx]),
                xytext=(0, 3),
                textcoords="offset points",
                color=color,
                fontsize=8,
                ha="center",
                va="bottom",
            )
            ax_el.annotate(
                str(observation_order),
                (sample_times_hst[mid_idx], elevations[mid_idx]),
                xytext=(0, -3),
                textcoords="offset points",
                color=color,
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="top",
            )
            slew_theta = np.deg2rad(azimuths[scheduled_mask])
            slew_radius = elevations[scheduled_mask]
            ax_slew.plot(
                slew_theta,
                slew_radius,
                color=color,
                linestyle="none",
                marker="o",
                markersize=3,
                label=f"{observation_order} {label}",
            )
            ax_slew.annotate(
                str(observation_order),
                (np.deg2rad(azimuths[mid_idx]), elevations[mid_idx]),
                xytext=(0, 8),
                textcoords="offset points",
                color=color,
                fontsize=10,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

    ax_el.plot(
        sample_times_hst,
        moon_altitude,
        color="black",
        linewidth=2.0,
        label="Moon elevation",
    )

    ax_el.set_title(f"Visibility for {selected_date.strftime('%Y-%m-%d')}")
    ax_el.set_xlabel("HST")
    ax_el.set_ylabel("Elevation [deg]")
    ax_aux.set_ylabel("InR [deg]")
    ax_el.set_ylim(0, 90)
    ax_aux.set_ylim(-180, 180)
    ax_el.set_xlim(hst_start.to_pydatetime(), hst_stop.to_pydatetime())
    ax_el.grid(True, alpha=0.3)

    ax_el.legend(loc="upper left", fontsize=8)

    ax_slew.set_theta_zero_location("S")
    ax_slew.set_theta_direction(1)
    ax_slew.set_thetagrids(
        np.arange(0, 360, 45),
        labels=["S\n0°", "45°", "W\n90°", "135°", "N\n180°", "225°", "E\n270°", "315°"],
    )
    elevation_ticks = np.array([15, 30, 50, 70])
    ax_slew.set_rticks(elevation_ticks)
    ax_slew.set_yticklabels([f"{elevation}°" for elevation in elevation_ticks])
    ax_slew.set_rlim(90, 0)
    ax_slew.set_rlabel_position(180)
    ax_slew.grid(True, alpha=0.35)
    ax_slew.legend(
        loc="upper left",
        bbox_to_anchor=(1.05, 1.0),
        fontsize=8,
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _load_design_summary(parentPath: str, ssp: bool):
    """Load design summary CSV and return (pfsDesignDir, df_design).

    Handles both PPP output layout (ssp=False) and SSP layout.
    """
    if not ssp:
        pfsDesignDir = f"{parentPath}/design"
        df_design = pd.read_csv(
            f"{parentPath}/summary_reconfigure_ppp-ppp+qplan_output.csv"
        )
        df_design["observation_time"] = pd.to_datetime(
            df_design["observation_time"], format="%Y-%m-%dT%H:%M:%SZ"
        )
        df_design["observation_time_stop"] = (
            df_design["observation_time"] + pd.DateOffset(seconds=1260)
        ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        pfsDesignDir = parentPath
        df_design = pd.read_csv(
            os.path.join(parentPath, "..", f"{parentPath[-2:]}_summary_reconfigure.csv")
        )
        df_design["observation_time"] = pd.to_datetime(
            df_design["ppc_obstime_utc"], format="%Y-%m-%dT%H:%M:%SZ"
        )
        df_design["observation_time_stop"] = (
            df_design["observation_time"]
            + pd.to_timedelta(df_design["ppc_exptime"], unit="s")
        ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    return pfsDesignDir, df_design


def _add_inr_columns(df_design: pd.DataFrame) -> pd.DataFrame:
    """Compute azimuth, InR, and elevation at start/stop for all entries.

    Returns the modified DataFrame (in-place-and-return for convenience).
    """
    df_design[["az1", "inr1", "el1"]] = df_design.apply(
        lambda row: pd.Series(calc_inr(row, obstime=row["observation_time"])), axis=1
    )
    df_design[["az2", "inr2", "el2"]] = df_design.apply(
        lambda row: pd.Series(calc_inr(row, obstime=row["observation_time_stop"])),
        axis=1,
    )
    return df_design


def _warn_duplicate_fibers(pfsDesign0):
    """Log a warning if a PfsDesign contains duplicated fiber IDs."""
    df_t = pd.DataFrame({"fiberId": pfsDesign0.fiberId, "obCode": pfsDesign0.obCode})
    index_dup = df_t.duplicated(subset=["fiberId"], keep=False)
    if sum(index_dup) > 0:
        logger.warning(
            f"[Validation of output] There are duplicated fibers: {df_t[index_dup]}"
        )


def _warn_patrol_region_violations(pfsDesign0, bench, fibId, designId, ppc_code):
    """Log warnings for targets placed outside their cobra patrol regions."""
    fiber_id = np.asarray(pfsDesign0.fiberId, dtype=int)
    cobra_ids_raw = np.array(
        [fibId.fiberIdToCobraId(int(fid)) for fid in fiber_id], dtype=int
    )
    # Keep only cobra IDs that fall within the bench cobra range before
    # converting from the 1-based IDs returned by FiberIds to 0-based indices.
    valid_mask = cobra_ids_raw <= len(bench.cobras.centers)
    fiber_id = fiber_id[valid_mask]
    cobra_idx = cobra_ids_raw[valid_mask] - 1

    centers = bench.cobras.centers[cobra_idx]
    target_pfi = np.asarray(pfsDesign0.pfiNominal, dtype=float)[valid_mask]
    target_pfi_x = target_pfi[:, 0]
    target_pfi_y = target_pfi[:, 1]
    ob_code = np.asarray(pfsDesign0.obCode)[valid_mask]

    l1 = np.asarray(bench.cobras.L1, dtype=float)
    l2 = np.asarray(bench.cobras.L2, dtype=float)
    if l1.ndim == 0:
        l1 = np.full(len(cobra_idx), l1, dtype=float)
    else:
        l1 = l1[cobra_idx]
    if l2.ndim == 0:
        l2 = np.full(len(cobra_idx), l2, dtype=float)
    else:
        l2 = l2[cobra_idx]

    outer = l1 + l2
    inner = np.abs(l1 - l2)
    fiber_x = centers.real
    fiber_y = centers.imag
    r = np.hypot(target_pfi_x - fiber_x, target_pfi_y - fiber_y)

    df_patrol = pd.DataFrame(
        {
            "ppc_code": ppc_code,
            "designId": f"0x{designId:016x}",
            "fiberId": fiber_id,
            "fiber_x": fiber_x,
            "fiber_y": fiber_y,
            "ob_code": ob_code,
            "target_pfi_x": target_pfi_x,
            "target_pfi_y": target_pfi_y,
            "r": r,
            "inner": inner,
            "outer": outer,
        }
    )

    cobra_outer = df_patrol.loc[r > outer].reset_index(drop=True)
    cobra_inner = df_patrol.loc[r < inner].reset_index(drop=True)

    if not cobra_outer.empty:
        logger.warning(
            "[Validation of output] Targets are outside cobra outer patrol regions "
            f"({ppc_code}, 0x{designId:016x}):\n{cobra_outer.to_string(index=False)}"
        )

    if not cobra_inner.empty:
        logger.warning(
            "[Validation of output] Targets are inside cobra inner patrol regions "
            f"({ppc_code}, 0x{designId:016x}):\n{cobra_inner.to_string(index=False)}"
        )


def _warn_too_bright_guidestars(ppc_ra, ppc_dec, ppc_pa, ppc_obstime_utc, conf):
    """Query Gaia for very bright guide stars and return a DataFrame of results.

    Returns an empty DataFrame if none found.
    """
    guidestars_toobright = sfa.designutils.generate_guidestars_from_gaiadb(
        ppc_ra,
        ppc_dec,
        ppc_pa,
        ppc_obstime_utc,  # obstime should be in UTC
        telescope_elevation=None,
        conf=conf,
        guidestar_mag_min=0,
        guidestar_mag_max=12,
        guidestar_neighbor_mag_min=21.0,
        guidestar_minsep_deg=0.0002778,
    )
    df_guidestars_toobright = pd.DataFrame(
        {
            "agId": guidestars_toobright.agId,
            "objId": guidestars_toobright.objId,
            "ra": guidestars_toobright.ra,
            "dec": guidestars_toobright.dec,
            "magnitude": guidestars_toobright.magnitude,
            "passband": guidestars_toobright.passband,
        }
    )
    if not df_guidestars_toobright.empty:
        logger.warning(
            f"[Validation of output] There are too bright guide stars: {df_guidestars_toobright}"
        )
    return df_guidestars_toobright


_NAKED_EYE_PLANETS = ["mercury", "venus", "mars", "jupiter", "saturn"]
_PLANET_MINSEP_DEG_DEFAULT = 3.0


def _warn_nearby_bright_planets(ppc_ra, ppc_dec, ppc_obstime_utc, minsep_deg=None):
    """Check naked-eye planet positions against the pointing center.

    Returns a DataFrame (possibly empty) of planets within `minsep_deg`.
    """
    if minsep_deg is None:
        minsep_deg = _PLANET_MINSEP_DEG_DEFAULT

    obstime = Time(ppc_obstime_utc)
    pointing = SkyCoord(ra=ppc_ra * u.deg, dec=ppc_dec * u.deg)

    rows = []
    for planet in _NAKED_EYE_PLANETS:
        body = get_body(planet, obstime, location=SUBARU_LOCATION)
        separation_deg = pointing.separation(body).deg
        if separation_deg < minsep_deg:
            rows.append(
                {
                    "planet": planet,
                    "ra": body.ra.deg,
                    "dec": body.dec.deg,
                    "separation_deg": separation_deg,
                }
            )

    df_planets_nearby = pd.DataFrame(
        rows, columns=["planet", "ra", "dec", "separation_deg"]
    )
    if not df_planets_nearby.empty:
        logger.warning(
            "[Validation of output] Bright planet(s) within "
            f"{minsep_deg} deg of the pointing center:\n"
            f"{df_planets_nearby.to_string(index=False)}"
        )
    return df_planets_nearby


def _find_unassigned_bright_nearby(
    pfsDesign0, bench, fibId, ppc_ra, ppc_dec, ppc_pa, conf
):
    """Search for bright Gaia sources around unassigned fibers.

    Returns a DataFrame (possibly empty) with columns matching the original script.
    """
    unassigened_fibers = pfsDesign0[pfsDesign0.targetType == 4].fiberId
    df_unassigned_toobright = pd.DataFrame()

    df_gaia_toobright_all = sfa.dbutils.generate_targets_from_gaiadb(
        ppc_ra,
        ppc_dec,
        conf=conf,
        search_radius=1.5,
        band_select="phot_g_mean_mag",
        mag_min=-2.0,
        mag_max=12.0,
        good_astrometry=False,
        write_csv=False,
    )

    if df_gaia_toobright_all.empty:
        return df_unassigned_toobright

    radius_check = conf["sfa"]["fill_unassign_radius_check"]

    for unfib in unassigened_fibers:
        if (
            pfsDesign0[pfsDesign0.fiberId == unfib].fiberStatus
            != FiberStatus.BROKENFIBER
        ):
            cidx = fibId.fiberIdToCobraId(unfib) - 1
            ccenter = bench.cobras.centers[cidx]
            un_ra, un_dec = sfa.designutils.get_skypos_cobra(
                ccenter, pfsDesign0.obstime, ppc_ra, ppc_dec, ppc_pa
            )

            diff = np.hypot(
                (df_gaia_toobright_all["ra"] - un_ra) * np.cos(np.deg2rad(un_dec)),
                df_gaia_toobright_all["dec"] - un_dec,
            )
            df_gaia_toobright = df_gaia_toobright_all.loc[
                diff < radius_check
            ].reset_index(drop=True)

            if not df_gaia_toobright.empty:
                coord_fiber = SkyCoord(ra=un_ra, dec=un_dec, unit="deg", frame="icrs")
                coord_gaia = SkyCoord(
                    ra=df_gaia_toobright["ra"],
                    dec=df_gaia_toobright["dec"],
                    unit="deg",
                    frame="icrs",
                )
                sep = coord_fiber.separation(coord_gaia).arcsecond
                df_tmp = pd.DataFrame(
                    {
                        "fiber_id": [unfib] * len(df_gaia_toobright),
                        "fiber_ra": [un_ra] * len(df_gaia_toobright),
                        "fiber_dec": [un_dec] * len(df_gaia_toobright),
                        "source_id": df_gaia_toobright.source_id,
                        "ra": df_gaia_toobright.ra,
                        "dec": df_gaia_toobright.dec,
                        "magnitude": df_gaia_toobright.phot_g_mean_mag,
                        "separation_arcsec": sep,
                    }
                )
                if len(df_unassigned_toobright) == 0:
                    df_unassigned_toobright = df_tmp.copy()
                else:
                    df_unassigned_toobright = pd.concat(
                        [df_unassigned_toobright, df_tmp]
                    )

                logger.warning(
                    f"[Validation of output] There are {len(df_gaia_toobright)} bright stars nearby fiber {unfib}:\n{df_tmp}"
                )

    return df_unassigned_toobright


def _build_df_fib(pfsDesign0):
    """Construct the per-fiber DataFrame used for plotting and checks.

    This preserves the original logic and column names.
    """
    pfsflux = np.array([a[0] if len(a) > 0 else np.nan for a in pfsDesign0.psfFlux])
    totalflux = np.array([a[0] if len(a) > 0 else np.nan for a in pfsDesign0.totalFlux])

    # Combine the pfs/total Flux for validation plot
    pfsflux_l = []
    pfsflux_f = []
    try:
        filt = pfsDesign0[pfsDesign0.targetType == 3].filterNames[0][0]
    except Exception:
        filt = None

    for t, fl, a, b in zip(
        pfsDesign0.targetType,
        pfsDesign0.filterNames,
        pfsDesign0.totalFlux,
        pfsDesign0.psfFlux,
    ):
        if t == 3:  # TargetType.FLUXSTD
            pfsflux_l.append(b[0])
            pfsflux_f.append(fl[0])
        elif t == 1:  # TargetType.SCIENCE
            if filt is not None and filt in fl:
                # Preserve the original branching behaviour (note: original used `if not np.nan`)
                pfsflux_l.append(
                    a[fl.index(filt)]
                    if not np.isnan(a[fl.index(filt)])
                    else b[fl.index(filt)]
                )
                pfsflux_f.append(filt)
            else:
                indices = [i for i, item in enumerate(fl) if ~np.isin(item, ["none", "nan"])]
                pfsflux_l.append(
                    a[indices[0]] if not np.isnan(a[indices[0]]) else b[indices[0]]
                )
                pfsflux_f.append(fl[indices[0]])
        else:
            pfsflux_l.append(np.nan)
            pfsflux_f.append("none")

    pfsflux_plot = np.array(pfsflux_l)
    pfsflux_plot_filter = np.array(pfsflux_f)

    df_fib = pd.DataFrame(
        data=np.column_stack(
            (
                pfsDesign0.fiberId,
                pfsDesign0.targetType,
                pfsDesign0.fiberStatus,
                pfsDesign0.pfiNominal,
                pfsDesign0.spectrograph,
                pfsDesign0.fiberHole,
                pfsflux,
                totalflux,
                pfsDesign0.catId,
                pfsflux_plot,
                pfsflux_plot_filter,
            )
        ),
        columns=[
            "fiberId",
            "targetType",
            "fiberStatus",
            "pfi_x",
            "pfi_y",
            "spec",
            "fh",
            "pfsFlux",
            "totalFlux",
            "catId",
            "pfsFlux_plot",
            "pfsflux_plot_filter",
        ],
    )

    # Set column types and derived columns
    df_fib["proposalId"] = pfsDesign0.proposalId
    df_fib["pfsFlux"] = df_fib.pfsFlux.astype(float)
    df_fib["totalFlux"] = df_fib.totalFlux.astype(float)
    df_fib["pfsFlux_plot"] = df_fib.pfsFlux_plot.astype(float)
    df_fib["pfi_x"] = df_fib.pfi_x.astype(float)
    df_fib["pfi_y"] = df_fib.pfi_y.astype(float)
    df_fib["cadId"] = df_fib.catId.astype(int)
    df_fib["targetType"] = df_fib.targetType.astype(int)
    df_fib["fiberStatus"] = df_fib.fiberStatus.astype(int)
    df_fib["fiberId"] = df_fib.fiberId.astype(int)

    df_fib["psfMag"] = df_fib["pfsFlux"].apply(njy_mag)
    df_fib["totalMag"] = df_fib["totalFlux"].apply(njy_mag)
    df_fib["obCode"] = pfsDesign0.obCode
    df_fib["pfsMag_plot"] = df_fib["pfsFlux_plot"].apply(njy_mag)

    return df_fib


def _build_df_ag(pfsDesign0):
    """Return a DataFrame of AG positions in PFI coordinates for plotting."""
    df_ag = pd.DataFrame(
        data=np.column_stack(
            (
                pfsDesign0.guideStars.agX,
                pfsDesign0.guideStars.agY,
                pfsDesign0.guideStars.magnitude,
                pfsDesign0.guideStars.agId,
            )
        ),
        columns=["agx", "agy", "agMag", "camId"],
    )
    df_ag["camId"] = df_ag["camId"].astype(int)
    arr = df_ag[["camId", "agx", "agy"]].values
    pfix = []
    pfiy = []
    for a in arr:
        x, y = ag_pixel_to_pfimm(int(a[0]), a[1], a[2])
        pfix.append(x)
        pfiy.append(y)
    df_ag["ag_pfi_x"] = np.array(pfix)
    df_ag["ag_pfi_y"] = np.array(pfiy)
    return df_ag


def _load_ppp_targets_qa_reference_n(parentPath: str) -> pd.DataFrame:
    """Load PPP obList.ecsv and return rows with qa_reference_arm == 'n'.

    Returns an empty DataFrame if the file can't be read or expected columns
    are missing.
    """
    oblist_path = os.path.join(parentPath, "ppp", "obList.ecsv")
    if not os.path.exists(oblist_path):
        logger.warning(f"PPP obList.ecsv not found: {oblist_path}")
        return pd.DataFrame()

    try:
        tbl = Table.read(oblist_path, format="ecsv")
        df = tbl.to_pandas()
    except Exception as e:
        logger.warning(f"Failed to read PPP obList.ecsv ({oblist_path}): {e}")
        return pd.DataFrame()

    if "qa_reference_arm" not in df.columns:
        logger.warning(
            f"PPP obList.ecsv missing 'qa_reference_arm' column: {oblist_path}"
        )
        return pd.DataFrame()

    df_n = df[df["qa_reference_arm"].astype(str).str.strip().str.lower() == "n"]
    return df_n


def _format_float_1dp_max(value):
    """Format numeric values with at most one digit after the decimal point."""
    if pd.isna(value):
        return value
    return f"{float(value):.1f}".rstrip("0").rstrip(".")


def validation(parentPath, figpath, save, show, ssp, conf):
    """Run validation for all PfsDesigns found in the summary at `parentPath`.

    Parameters
    - parentPath: top-level directory containing PPP or SSP outputs
    - figpath: directory to write figures and the HTML report
    - save, show: booleans controlling plotting behaviour
    - ssp: if True, use SSP summary layout; otherwise use PPP layout
    - conf: configuration dict used for external queries and data paths
    """
    # Load design summary and normalize observation times
    pfsDesignDir, df_design = _load_design_summary(parentPath, ssp)

    # Save visibility plot alongside validation_report.html during validation step.
    # selected_date is derived from summary CSV observation_time in save_visibility_plot().
    summary_csv_path = os.path.join(parentPath, "summary_reconfigure_ppp-ppp+qplan_output.csv")
    visibility_png_path = os.path.join(figpath, "visibility_plot.png")
    if os.path.exists(summary_csv_path):
        try:
            save_visibility_plot(summary_csv_path, visibility_png_path)
        except Exception as e:
            logger.warning(f"Failed to save visibility plot: {e}")
    else:
        logger.warning(f"Visibility summary CSV not found: {summary_csv_path}")

    """ Skip now as new n2 detector has been installed
    # open-use only: read target table first and keep only qa_reference_arm == 'n'
    if not ssp:
        df_tgt_n = _load_ppp_targets_qa_reference_n(parentPath)
        ob_codes_qa_n = set(df_tgt_n["ob_code"].astype(str).str.strip())
    else:
        ob_codes_qa_n = set()
    #"""

    # Compute InR/El at start and stop times
    df_design = _add_inr_columns(df_design)

    # InR/El columns were added by _add_inr_columns above.
    # (Kept for backward compatibility and readability.)

    # Make pdf files and store the statistical data
    pfsDesignIds = (
        df_design["design_filename"]
        .str.split(r"-|\.", regex=True, expand=True)[1]
        .map(lambda x: int(x, 16))
    )

    # This routine just combines a few cells in "trial" section
    df_ch = pldes.init_check_design()

    # Bench and fiber mappings are shared across designs; set them up once.
    bench = sfa.nfutils.getBench(
        conf["packages"]["pfs_instdata_dir"],
        conf["sfa"]["cobra_coach_dir"],
        conf["sfa"]["dot_margin"],
    )

    fibId = FiberIds(
        path=os.path.join(conf["packages"]["pfs_utils_dir"], "data", "fiberids")
    )

    """ Skip now as new n2 detector has been installed
    cobra_idx_n2 = fibId.cobrasForSpectrograph(spectrographId=2)
    cobra_idx_n2 = cobra_idx_n2[cobra_idx_n2 <= 2394]
    cobra_id_n2 = cobra_idx_n2 + 1
    fiber_id_n2 = fibId.cobraIdToFiberId(cobra_id_n2)
    #"""

    # Accumulate bright sources near unassigned fibers across all designs
    df_all_unassigned_toobright = pd.DataFrame()
    planet_minsep_deg = conf["validation"].get(
        "planet_minsep_deg", _PLANET_MINSEP_DEG_DEFAULT
    )

    count = 0
    for designId in pfsDesignIds:
        pfsDesign0 = PfsDesign.read(designId, dirName=pfsDesignDir)
        pfsDesign0.validate()
        print(f"{pfsDesign0.designName}, {pfsDesign0.arms}")

        ppc_code_ = pfsDesign0.designName

        # check fiber duplicates
        _warn_duplicate_fibers(pfsDesign0)
        _warn_patrol_region_violations(pfsDesign0, bench, fibId, designId, ppc_code_)

        # check bright stars in the guiding field
        ppc_ra = pfsDesign0.raBoresight
        ppc_dec = pfsDesign0.decBoresight
        ppc_pa = pfsDesign0.posAng
        if not ssp:
            ppc_obstime_utc = df_design["observation_time"][count]
        else:
            ppc_obstime_utc = df_design["ppc_obstime_utc"][count]

        count += 1

        if ssp:
            df_guidestars_toobright = pd.DataFrame(
                columns=["agId", "objId", "ra", "dec", "magnitude", "passband"]
            )
        else:
            df_guidestars_toobright = _warn_too_bright_guidestars(
                ppc_ra, ppc_dec, ppc_pa, ppc_obstime_utc, conf
            )

        # check naked-eye planets too close to the pointing center
        df_planets_nearby = _warn_nearby_bright_planets(
            ppc_ra, ppc_dec, ppc_obstime_utc, minsep_deg=planet_minsep_deg
        )
        planet_nearby_str = ", ".join(
            f"{row.planet} ({row.separation_deg:.1f}°)"
            for row in df_planets_nearby.itertuples()
        )

        # check bright stars nearby unassigned fibers including disabled fibers
        # Use pre-initialized bench and fiber-id mapping created outside the loop.

        # Find bright Gaia sources near unassigned fibers
        df_unassigned_toobright = _find_unassigned_bright_nearby(
            pfsDesign0, bench, fibId, ppc_ra, ppc_dec, ppc_pa, conf
        )

        # Accumulate unassigned-bright objects to write once after all designs processed
        if not df_unassigned_toobright.empty:
            if len(df_all_unassigned_toobright) == 0:
                df_all_unassigned_toobright = df_unassigned_toobright.copy()
            else:
                df_all_unassigned_toobright = pd.concat(
                    [df_all_unassigned_toobright, df_unassigned_toobright],
                    ignore_index=True,
                )

        # Build per-fiber DataFrame and check magnitudes
        df_fib = _build_df_fib(pfsDesign0)

        """ Skip now as new n2 detector has been installed 
        # search for targets requesting n but allocated with n2 cobra
        if len(ob_codes_qa_n) > 0:
            fiber_id_n2_for_plot = (
                df_fib.loc[
                    df_fib["fiberId"].isin(fiber_id_n2)
                    & df_fib["obCode"].astype(str).str.strip().isin(ob_codes_qa_n),
                    "fiberId",
                ]
                .astype(int)
                .unique()
                .tolist()
            )
        else:
            fiber_id_n2_for_plot = []
        """

        df_too_bright = df_fib[(df_fib["psfMag"] < 13) | (df_fib["totalMag"] < 13)]
        if not df_too_bright.empty:
            logger.warning(
                f"[Validation of output] Too bright sources with psfMag or totalMag < 13 (0x{designId:016x}, {pfsDesign0.designName}): {df_too_bright}"
            )

        df_fib["sector"] = pldes.get_field_sector2(df_fib)

        df_ag = _build_df_ag(pfsDesign0)

        if not df_unassigned_toobright.empty:
            unfib_bright = df_unassigned_toobright["fiber_id"].unique().tolist()
        else:
            unfib_bright = []

        df = pldes.check_design(
            designId,
            ppc_code_,
            df_fib,
            df_ag,
            df_guidestars_toobright,
            n_unfib_bright=len(unfib_bright),
        )
        df["planet_nearby"] = planet_nearby_str
        df_ch = pd.concat([df_ch, df], ignore_index=True)
        title = f"designId=0x{designId:016x} ({pfsDesign0.raBoresight:.2f},{pfsDesign0.decBoresight:.2f},PA={pfsDesign0.posAng:.1f})\n{ppc_code_}"
        fname = f"{figpath}/check_0x{designId:016x}"
        pldes.plot_FoV(
            df_fib,
            df_ag,
            alpha=1.0,
            title=title,
            fname=fname,
            save=save,
            show=show,
            pa=pfsDesign0.posAng,
            conf=conf,
            unfib_bright=unfib_bright,
            fiber_id_n2=[],
            #fiber_id_n2=fiber_id_n2_for_plot,
        )

    # After processing all designs, optionally save a single CSV containing
    # all bright sources found near unassigned fibers.
    if (
        conf["validation"]["save_unassign_toobright"]
        and not df_all_unassigned_toobright.empty
    ):
        out_path = os.path.join(figpath, "df_unassign_bright_nearby.csv")
        df_all_unassigned_toobright.to_csv(out_path, index=False)

    for column in ("az1", "az2", "inr1", "inr2", "el1", "el2"):
        df_ch[column] = df_design[column]
    coordinate_columns = (
        ("ppc_ra", "ppc_dec", "ppc_pa")
        if {"ppc_ra", "ppc_dec", "ppc_pa"}.issubset(df_design.columns)
        else ("ra_center", "dec_center", "pa_center")
    )
    for output_column, source_column in zip(
        ("ppc_ra", "ppc_dec", "ppc_pa"), coordinate_columns
    ):
        df_ch[output_column] = df_design[source_column].to_numpy()
    df_ch["ppc_priority"] = (
        df_design["ppc_priority"].to_numpy()
        if "ppc_priority" in df_design.columns
        else np.nan
    )
    df_ch["observation_time_hst"] = (
        pd.to_datetime(df_design["observation_time"], utc=True)
        .dt.tz_convert("Pacific/Honolulu")
        .dt.strftime("%Y-%m-%d %H:%M:%S")
        .to_numpy()
    )

    desired_order = [
        "designId",
        "ppc_code",
        "ppc_ra",
        "ppc_dec",
        "ppc_pa",
        "ppc_priority",
        "observation_time_hst",
        "az1",
        "az2",
        "inr1",
        "inr2",
        "el1",
        "el2",
        "unfib_bright",
        "planet_nearby",
        "ag1",
        "ag2",
        "ag3",
        "ag4",
        "ag5",
        "ag6",
        "ag_sum",
        "sky_mean",
        "sky_std",
        "sky_min",
        "sky_max",
        "sky_sum",
        "std_mean",
        "std_std",
        "std_min",
        "std_max",
        "std_sum",
    ]

    existing = [c for c in desired_order if c in df_ch.columns]
    remaining = [c for c in df_ch.columns if c not in existing]

    df_ch = df_ch[existing + remaining]

    one_decimal_columns = [
        "ppc_ra",
        "ppc_dec",
        "ppc_pa",
        "ppc_priority",
        "az1",
        "az2",
        "inr1",
        "inr2",
        "el1",
        "el2",
        "unfib_bright",
        "ag1",
        "ag2",
        "ag3",
        "ag4",
        "ag5",
        "ag6",
        "ag_sum",
        "sky_mean",
        "sky_std",
        "sky_min",
        "sky_max",
        "sky_sum",
        "std_mean",
        "std_std",
        "std_min",
        "std_max",
        "std_sum",
    ]
    formatted_one_decimal_columns = [
        column for column in one_decimal_columns if column in df_ch.columns
    ]

    # """
    styled_html = (
        df_ch.style.map(pldes.colour_background_warning_sky_min, subset=["sky_min"])
        .map(pldes.colour_background_warning_std_min, subset=["std_min"])
        .map(pldes.colour_background_warning_sky_tot, subset=["sky_sum"])
        .map(pldes.colour_background_warning_std_tot, subset=["std_sum"])
        .map(
            pldes.colour_background_warning_ag_min,
            subset=["ag1", "ag2", "ag3", "ag4", "ag5", "ag6"],
        )
        .map(pldes.colour_background_warning_ag_tot, subset=["ag_sum"])
        .map(pldes.colour_background_warning_inr, subset=["inr1", "inr2"])
        .map(pldes.colour_background_warning_el, subset=["el1", "el2"])
        .map(pldes.colour_background_warning_unfib, subset=["unfib_bright"])
        .format(_format_float_1dp_max, subset=formatted_one_decimal_columns)
    )
    # """

    # Convert the Styler object to an HTML string
    html_str = styled_html.to_html()

    with open(os.path.join(figpath, "validation_report.html"), "w") as f:
        f.write(html_str)
        f.close()
