from typing import Union

import numpy as np
import xarray as xr


def time_normalize(
    array: xr.DataArray,
    time_vector: Union[xr.DataArray, np.array] = None,
    n_frames: int = 100,
    norm_time: bool = False,
) -> xr.DataArray:
    if time_vector is None:
        if norm_time:
            first_last_time = (0, 99)
            array["time"] = np.linspace(
                first_last_time[0],
                first_last_time[1],
                array["time"].shape[0],
            )
        else:
            first_last_time = (array.time.values[0], array.time.values[-1])
        time_vector = np.linspace(first_last_time[0], first_last_time[1], n_frames)
    return array.interp(time=time_vector)


def interpolate_missing_data(array: xr.DataArray) -> xr.DataArray:
    # Fill the missing data using linear interpolation
    interpolated_array = array.interpolate_na(dim="time", method="linear")
    # If there are NaNs at the start or end of the trial, replace with zeros
    interpolated_array = interpolated_array.fillna(0.0)
    return interpolated_array