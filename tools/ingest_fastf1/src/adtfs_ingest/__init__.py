"""Isolated FastF1 ingestion tool for AD-TFS.

This package runs in its own environment because FastF1 3.8.3 requires pandas < 3. It only exports native
(non-interpolated) car and position streams to Parquet; the main ``adtfs`` package never imports FastF1.
"""

__version__ = "0.0.1"
