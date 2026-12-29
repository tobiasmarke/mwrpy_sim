import os

import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from matplotlib.axes import Axes
from matplotlib.pyplot import Figure

from .plot_meta import ATTRIBUTES, PlotMeta


def plot_sim_data(
    file_name: str,
    save_path: str,
    dpi: int = 120,
    show: bool = False,
):
    """Plots simulation data from a netCDF4 dataset.

    :param file_name: Path to the file containing simulation data.
    :param save_path: Path to save the plot..
    :param dpi: Dots per inch for the plot resolution.
    :param show: If True, display the plot interactively.
    :return:
    """
    fig, axes = _initialize_figure(3, 3, dpi)
    n_prof = None
    sim_data = netCDF4.Dataset(file_name)
    for ax, (var_name, meta) in zip(axes, ATTRIBUTES.items()):
        if var_name not in sim_data.variables and meta.source in (
            "profile",
            "c_bnd",
        ):
            data = np.ma.ones((1, sim_data.dimensions["height"].size)) * np.nan
        elif var_name not in sim_data.variables and meta.source == "1d":
            data = np.ma.ones((1,)) * np.nan
        else:
            data = sim_data.variables[var_name][:].data
            data = np.ma.masked_equal(data, -999.0)
            data *= 1000.0 if var_name == "lwc" else 1
            data *= 100.0 if "relative_humidity" in var_name else 1
        n_prof = int(len(data)) if var_name == "iwv" and n_prof is None else n_prof
        if meta.source == "c_bnd":
            _plot_cloud_boundary(
                ax, data, sim_data.variables["height"][:].data, var_name
            )
        else:
            if data.ndim == 1 or var_name == "irt":
                _plot_histogram(ax, data, meta, var_name)
            elif data.ndim == 2:
                _plot_profile(ax, data, sim_data.variables["height"][:].data)
                if var_name == "lwc":
                    _cloud_occurrence_percentage(ax, data)

        _set_axis(ax, meta)

    start_d, stop_d = _get_time_boundaries(sim_data.variables["time"][:].data)
    # Set the title for the figure
    _set_title(axes, sim_data.source, sim_data.site, start_d, stop_d, n_prof)

    # Save the figure
    _handle_saving(sim_data.site, sim_data.source, start_d, stop_d, save_path, show)
    plt.close(fig)


def _get_time_boundaries(time: np.ndarray) -> tuple[str, str]:
    """Returns the start and stop date from the time variable."""
    start_d = netCDF4.num2date(time[0], units="seconds since 2001-01-01 00:00:00")
    stop_d = netCDF4.num2date(time[-1], units="seconds since 2001-01-01 00:00:00")
    return str(start_d), str(stop_d)


def _initialize_figure(ncols: int, nrows: int, dpi: int) -> tuple[Figure, list[Axes]]:
    """Creates an empty figure according to the number of subplots."""
    fig, axes = plt.subplots(
        ncols=ncols,
        nrows=nrows,
        figsize=(12, 12),
        dpi=dpi,
        facecolor="white",
    )
    fig.subplots_adjust(left=0.06, right=0.73)
    return fig, axes.flatten()


def _handle_saving(
    site: str,
    source: str,
    start_d: str,
    stop_d: str | None,
    save_path: str,
    show: bool,
) -> None:
    """Saves plot."""
    if source == "standard_atmosphere":
        filename = f"mwrpy_sim_{site}.png"
    else:
        filename = (
            f"mwrpy_sim_{site}_{source}_{start_d}.png"
            if start_d == stop_d
            else f"mwrpy_sim_{site}_{source}_{start_d}_{stop_d}.png"
        )
    plt.savefig(
        str(os.path.join(save_path, filename)),
        bbox_inches="tight",
    )
    if show:
        plt.show()
    plt.close()


def _set_axis(ax, meta: PlotMeta) -> None:
    """Sets axis range and labels defined in PlotMeta."""
    pos = ax.get_position()
    y_label = "Height above m.s.l. (m)" if meta.source == "profile" else "Log frequency"
    if pos.x0 < 0.1:
        ax.set_ylabel(y_label)
    elif pos.x1 > 0.1:
        ax.set_yticklabels([])
    ax.set_xlabel(f"{meta.name} ({meta.xlabel})")
    ax.set_xlim(meta.plot_range)
    if meta.source in ("profile", "c_bnd"):
        ax.set_ylim(0, 10000)


def _set_title(
    axes,
    source: str,
    site: str,
    start_d: str,
    stop_d: str | None,
    n_prof: int | None,
) -> None:
    """Set the title for the figure."""
    if source == "standard_atmosphere":
        axes[1].set_title(
            f"MWRpy sim data (source: {source})",
            fontsize=16,
        )
    else:
        axes[1].set_title(
            f"MWRpy sim data for {site} (source: {source})\nfrom {start_d} to {stop_d} (n={n_prof})"
            if start_d != stop_d
            else f"MWRpy simulation data for {site} ({source})\non {start_d} (n={n_prof})",
            fontsize=16,
        )


def _plot_histogram(ax, data: np.ndarray, meta: PlotMeta, var_name: str) -> None:
    """Plots a histogram of the data."""
    assert meta.plot_range is not None, "Plot range must be defined in PlotMeta."
    ax.hist(
        data,
        bins=np.linspace(meta.plot_range[0], meta.plot_range[1], 25),
        density=True,
        alpha=0.6,
        color="black",
        linewidth=1.0,
        histtype="step",
        log=True,
    )
    ax.set_ylim([1e-3, 1e1])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.text(
        0.3,
        0.85,
        rf"$\overline{{{var_name}}}$: {str(np.round(np.ma.mean(data), 2))} {meta.xlabel}",
        transform=ax.transAxes,
        fontsize=12,
        color="black",
    )


def _plot_profile(ax, data: np.ndarray, height: np.ndarray) -> None:
    """Plots a mean profile and stdev of the data."""
    ax.fill_betweenx(
        height,
        np.ma.mean(data, axis=0) - np.ma.std(data, axis=0),
        np.ma.mean(data, axis=0) + np.ma.std(data, axis=0),
        color="black",
        alpha=0.3,
    )
    ax.plot(
        np.ma.mean(data, axis=0),
        height,
        color="black",
        linewidth=1.0,
    )


def _plot_cloud_boundary(
    ax, data: np.ma.MaskedArray, height: np.ndarray, var_name: str
) -> None:
    """Plots cloud boundary data."""
    i_bnd = np.where(data > 0)[1]
    c_dat = height[i_bnd]
    counts, bins = np.histogram(
        c_dat,
        bins=height,
    )
    ax.stairs(
        counts / len(c_dat) * 100.0,
        height,
        orientation="horizontal",
        color="black",
        alpha=0.6,
    )

    ax.text(
        0.3,
        0.925,
        rf"$\overline{{{var_name}}}$: {str(np.round(np.ma.mean(c_dat), 1))} m",
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        color="black",
    )


def _cloud_occurrence_percentage(ax, data: np.ma.MaskedArray) -> None:
    """Calculates and displays the cloud occurrence percentage from liquid water profiles."""
    c_dat = data[np.any(data[:, :] > 0.0, axis=1), 0]
    prc = (len(c_dat) / len(data)) * 100.0 if len(data) > 0 else None

    ax.text(
        0.3,
        0.925,
        f"cloudy: {str(np.round(prc, 1))} %" if prc is not None else "cloudy: -- %",
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
    )
