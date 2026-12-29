import datetime

import netCDF4
import numpy as np
import pytest
import xarray as xr

from mwrpy_sim import sim_mwr, utils
from mwrpy_sim.cli import _parse_args
from mwrpy_sim.data_tools.stability_indices import (
    ko_index,
    modify_prof_500m,
    p_ind,
)
from mwrpy_sim.plot.plotting import plot_sim_data
from mwrpy_sim.process_mwrpy_sim import _get_data_path
from mwrpy_sim.rad_trans.rad_trans_ir import _invplanck, _planck, run_rad_trans_ir


def test_append_data_concatenates_and_preserves_mask():
    original = {"temperature": np.ma.array([1.0, 2.0], mask=[False, True])}
    appended = utils.append_data(
        original, {"temperature": np.ma.array([3.0], mask=[False]), "time": [4]}
    )

    np.testing.assert_array_equal(appended["temperature"].data, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(appended["temperature"].mask, [False, True, False])
    np.testing.assert_array_equal(original["temperature"].mask, [False, True])
    np.testing.assert_array_equal(appended["time"], [4])


def test_date_helpers_cover_ranges_and_epoch_conversion():
    assert list(
        utils.date_range(datetime.date(2024, 2, 29), datetime.date(2024, 3, 1))
    ) == [datetime.date(2024, 2, 29)]
    assert list(
        utils.date_range(datetime.date(2024, 2, 29), datetime.date(2024, 2, 29))
    ) == [datetime.date(2024, 2, 29)]
    assert utils.seconds_since_epoch("2024081907") == 1_724_050_800
    assert utils.seconds2date(1_724_050_800, epoch=(1970, 1, 1)) == "2024081907"


def test_interpolate_2d_nearest_preserves_missing_values():
    values = np.ma.array([[1.0, 2.0], [3.0, 4.0]], mask=[[False, True], [False, False]])

    result = utils.interpolate_2d_nearest(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        values,
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )

    assert result.shape == (2, 2)
    assert result[0, 0] == 1.0
    assert np.ma.getmaskarray(result).any()


def test_simarray_converts_numeric_strings_and_rejects_other_values():
    integer = sim_mwr.SimArray("12", "count")
    floating = sim_mwr.SimArray("12.5", "value", units_from_user="K")

    assert integer.data.item() == 12
    assert integer.data_type == "i4"
    assert floating.data.item() == 12.5
    assert floating.data_type == "f4"
    assert floating.units == "K"
    with pytest.raises(ValueError, match="Incorrect SimArray input"):
        sim_mwr.SimArray(object(), "invalid")  # type: ignore [arg-type]


def test_init_file_writes_dimensions_variables_and_global_attributes(tmp_path):
    output_file = tmp_path / "simulation.nc"
    arrays = {
        "time": sim_mwr.SimArray(np.array([0, 60]), "time", dimensions=("time",)),
        "air_temperature": sim_mwr.SimArray(
            np.array([[280.0, 275.0, 270.0], [281.0, 276.0, 271.0]]),
            "air_temperature",
            units_from_user="K",
            dimensions=("time", "height"),
        ),
    }

    with sim_mwr.init_file(
        str(output_file),
        {"time": 2, "height": 3},
        arrays,
        {"site": "test", "altitude": 12.0, "missing": None},
    ):
        pass

    with netCDF4.Dataset(output_file) as dataset:
        assert dataset.dimensions["time"].size == 2
        assert dataset.variables["air_temperature"].dimensions == ("time", "height")
        assert dataset.variables["air_temperature"].units == "K"
        np.testing.assert_array_equal(
            dataset.variables["air_temperature"][:],
            [[280.0, 275.0, 270.0], [281.0, 276.0, 271.0]],
        )
        assert dataset.site == "test"
        assert dataset.altitude == "12.0"
        assert dataset.missing == ""
        assert dataset.mwrpy_sim_version
        assert dataset.processed.endswith(" UTC")


def test_plot_sim_data_writes_a_plot_from_a_netcdf_file(tmp_path):
    input_file = tmp_path / "input.nc"
    with netCDF4.Dataset(input_file, "w") as dataset:
        dataset.createDimension("time", 2)
        dataset.createDimension("height", 4)
        dataset.createDimension("wavelength", 1)
        time = dataset.createVariable("time", "i4", ("time",))
        time[:] = [0, 3600]
        height = dataset.createVariable("height", "f4", ("height",))
        height[:] = [0, 100, 200, 300]
        dataset.source = "ifs"
        dataset.site = "test"

        one_dimensional = {
            "lwp": [0.1, 0.2],
            "iwv": [10.0, 11.0],
        }
        for name1d, values1d in one_dimensional.items():
            variable1d = dataset.createVariable(name1d, "f4", ("time",))
            variable1d[:] = values1d

        irt = dataset.createVariable("irt", "f4", ("time", "wavelength"))
        irt[:] = [[250.0], [251.0]]
        two_dimensional_float = {
            "lwc": [[0.0, 0.001, 0.0, 0.0], [0.0, 0.002, 0.0, 0.0]],
            "relative_humidity": [[50.0, 60.0, 70.0, 80.0], [51.0, 61.0, 71.0, 81.0]],
            "absolute_humidity": [
                [0.001, 0.002, 0.003, 0.004],
                [0.001, 0.002, 0.003, 0.004],
            ],
            "air_temperature": [
                [280.0, 275.0, 270.0, 265.0],
                [281.0, 276.0, 271.0, 266.0],
            ],
        }
        for namef, valuesf in two_dimensional_float.items():
            variablef = dataset.createVariable(namef, "f4", ("time", "height"))
            variablef[:] = valuesf

        two_dimensional_int = {
            "cbh": [[0, 1, 0, 0], [0, 1, 0, 0]],
            "cth": [[0, 0, 1, 0], [0, 0, 1, 0]],
        }
        for namei, valuesi in two_dimensional_int.items():
            variablei = dataset.createVariable(namei, "i4", ("time", "height"))
            variablei[:] = valuesi

    plot_sim_data(str(input_file), str(tmp_path))

    assert list(tmp_path.glob("mwrpy_sim_test_ifs_*.png"))


def test_planck_and_inverse_planck_are_consistent():
    for wavenumber, temperature in ((900.0, 240.0), (1000.0, 280.0), (1200.0, 300.0)):
        radiance = _planck(np.array(wavenumber), np.array(temperature))
        assert _invplanck(wavenumber, float(radiance)) == pytest.approx(temperature)


def test_run_ir_uses_dataset_heights_in_kilometers(monkeypatch):
    dataset = xr.Dataset(
        {
            "height": ("height", [0.0, 1000.0]),
            "T": ("height", [280.0, 270.0]),
            "rh": ("height", [0.5, 0.4]),
            "p": ("height", [1000.0, 900.0]),
            "lwc": ("height", [0.0, 0.001]),
        }
    )
    captured = {}

    def fake_effective_radius(lwc, **kwargs):
        captured["lwc"] = lwc.copy()
        return np.array([2.5, 3.0])

    def fake_calculate(*args):
        captured["args"] = args
        return np.array([250.0])

    monkeypatch.setattr(
        "mwrpy_sim.rad_trans.rad_trans_ir._effective_droplet_radius_mum",
        fake_effective_radius,
    )
    monkeypatch.setattr(
        "mwrpy_sim.rad_trans.rad_trans_ir.calculate_IR_band_TB", fake_calculate
    )

    result = run_rad_trans_ir(dataset, {"site": "test", "wavelength": [10.5]})

    np.testing.assert_array_equal(result.values, [250.0])
    np.testing.assert_array_equal(captured["args"][0], [0.0, 1.0])
    np.testing.assert_array_equal(captured["lwc"], [0.0, 0.001])


def test_stability_profile_helpers_average_lowest_levels_and_match_pressure():
    height = np.array([0.0, 250.0, 500.0, 750.0])
    temperature = np.array([[280.0, 278.0, 276.0, 274.0]])
    pressure = np.array([[100000.0, 97000.0, 94000.0, 91000.0]])
    dewpoint = temperature - 5.0

    t_mod, p_mod, td_mod = modify_prof_500m(height, temperature, pressure, dewpoint)

    np.testing.assert_allclose(t_mod, [[278.0, 274.0]])
    np.testing.assert_allclose(p_mod, [[97000.0, 91000.0]])
    np.testing.assert_allclose(td_mod, [[273.0, 269.0]])
    assert p_ind(950, pressure[0]) == 2
    assert p_ind(500, pressure[0]) is None
    assert ko_index(280.0, 250.0, 300.0, 290.0) == 10.0


def test_cli_parses_site_source_command_and_single_date():
    args = _parse_args(
        [
            "no-plot",
            "--site",
            "juelich",
            "--source",
            "standard_atmosphere",
            "--date",
            "2024-08-19",
        ]
    )

    assert args.command == "no-plot"
    assert args.site == "juelich"
    assert args.source == "standard_atmosphere"
    assert args.date == "2024-08-19"


def test_get_data_path_prefers_explicit_data_input_and_reports_missing_path():
    assert (
        _get_data_path("ifs", {"data_in": "/input/", "data_ifs": "/ifs-specific/"})
        == "/input/"
    )
    assert _get_data_path("ifs", {"data_ifs": "/ifs-specific/"}) == "/ifs-specific/"
    with pytest.raises(ValueError, match="no data path for source era5"):
        _get_data_path("era5", {})
