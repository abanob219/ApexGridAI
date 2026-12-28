# Data attribution and use

The commercial-building portfolio simulator is original deterministic synthetic data. No personal or client facility records are included.

The optional real-world benchmark uses **Steel Industry Energy Consumption**, published by Sathishkumar V E, Changsun Shin and Yongyun Cho (2021), UCI Machine Learning Repository, DOI [10.24432/C52G8C](https://doi.org/10.24432/C52G8C). [Official dataset page](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption), **CC BY 4.0** ([license](https://creativecommons.org/licenses/by/4.0/)). The dataset was downloaded from UCI on December 28, 2026 and checked against byte-level SHA-256 hashes. The original CSV is not redistributed in this project; use the explicit optional download helper. The resulting derived benchmark metrics and limited chronological trace are credited to that dataset.

- Archive SHA-256: d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef
- CSV SHA-256: 9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc

The benchmark sorts the original timestamps and validates a continuous 15-minute series. Only historical usage and calendar features are used, excluding simultaneous reactive power, power factors, CO2 and load-class fields. The prediction target is energy usage per 15-minute interval (kWh). No personal data, live facility access or claims of control are made.

Horizon-specific partition purge: at horizon h intervals, remove h−1 targets at the end of fitting, selection, and interval-calibration partitions. Verify the last target in each earlier partition is no later than the first subsequent prediction origin. This prevents horizon-boundary lookahead in the historical benchmark.
