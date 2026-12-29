<img width="311" height="172" alt="mwrpy_sim_logo" src="https://github.com/user-attachments/assets/c33605c3-3447-4624-820e-bd51e30d5a87" />


Repository for Simulating Microwave Radiometer and Infrared Brightness Temperatures

Note: The radiative transfer is based on [openMWR](https://github.com/DSchlebruegge/openMWR) (GPL-3.0),
which includes [libRadtran](https://www.libradtran.org/doku.php?id=start) for IR calculations. Both modules need to
be installed separately.

## Installation

From GitHub:

```shell
git clone https://github.com/tobiasmarke/mwrpy_sim.git
cd mwrpy_sim
python3 -m venv venv
source venv/bin/activate
pip3 install --upgrade pip
pip3 install .
```

MWRpy_sim requires Python 3.10 or newer.

## Configuration

The folder `mwrpy_sim/site_config/` contains site-specific configuration files,
defining the input (`data_<source>`) and output data paths etc., and the file
`config.yaml`, which defines the elevation angles, frequencies/wavelengths and height
grid. In addition, the following global specifications can be set:

| global_specs | Options                         | Description                                         |
|:-------------|:--------------------------------|:----------------------------------------------------|
| `mw_model`   | e.g. `R22`, `R24`               | Model for absorption calculations.                  |
| `clouds`     | `True`, `False`                 | Include (True) or skip (False) cloudy cases.        |
| `calc_clear`     | `True`, `False`                 | Include (True) or skip (False) calculations with LWC = 0.        |
| `rh_thres`     | e.g. `0.95`, `0.97`                 | Relative humidity threshold for cloud detection.    |
| `calc_ir`    | `True`, `False`                 | Calculate IR brightness temperatures.               |
| `ir_only`    | `True`, `False`                 | Only calculate IR (not MW) brightness temperatures. |
| `era5`       | `pressure`, `model`, `cloudnet` | ERA5 data source.                                   |

## Command line usage

MWRpy_sim can be run using the command line tool `mwrpy_sim/cli.py`:

    usage: mwrpy_sim/cli.py [-h] -s SITE --source SOURCE
                            [-d YYYY-MM-DD] [--start YYY-MM-DD] [--stop YYYY-MM-DD]
                            [{process,plot,no-plot,get_era5}]

Arguments:

| Short | Long       | Default           | Description                                                                        |
| :---- | :--------- | :---------------- | :--------------------------------------------------------------------------------- |
| `-s`  | `--site`   |                   | Site to process data from, e.g, `lindenberg`. Required.                            |
|       | `--source` |                   | Data source for radiative transfer calculations, e.g. `ifs`. Required.             |
| `-d`  | `--date`   |                   | Single date to be processed. Alternatively, `--start` and `--stop` can be defined. |
|       | `--start`  | `current day - 1` | Starting date.                                                                     |
|       | `--stop`   | `current day `    | Stopping date.                                                                     |

Supported data sources are:

| Input Type            | Description                    |
|:----------------------|:-------------------------------|
| `ifs`                 | IFS data from ECMWF.           |
| `gruan`               | GRUAN radiosonde data.         |
| `vaisala`             | Vaisala radiosonde data.       |
| `era5`                | ERA5 data from ECMWF.          |
| `obs`                | Cloudnet categorization data.          |
| `get_era5`            | Download ERA5 data from ECMWF. |
| `standard_atmosphere` | US Standard Atmosphere 1976.   |

Commands:

| Command    | Description                      |
| :--------- | :------------------------------- |
| `process`  | Process and plot data (default). |
| `plot`     | Plot input data statistics.      |
| `no-plot`  | Process data only (no plots).    |
| `get_era5` | Download ERA5 data from ECMWF.   |

Usage without site specific configuration file:

```shell
# Process data and save output file
from mwrpy_sim.process_mwrpy_sim import process_input

source = "era5"
date = "2023-01-01"
site_meta = {
    "site": "juelich",
    "gen": "G5",
    "altitude": 108.,
    "longitude": 6.407,
    "latitude": 50.906,
}
output_file = process_input(source, site_meta, start_date)

# Plot data
from mwrpy_sim.plot.plotting import plot_sim_data
save_path = "/test/plots/"
plot_sim_data(output_file, save_path)
```
