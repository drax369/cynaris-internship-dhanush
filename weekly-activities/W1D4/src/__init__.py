"""W1D4 — Exploratory Data Analysis (EDA) Package.

This package provides modular tools for loading, cleaning, inspecting,
and visualizing the Titanic passenger dataset.
"""

from .data_loader import load_titanic_dataset, get_raw_dataset_profile
from .data_cleaning import clean_titanic_dataset
from .eda_analysis import perform_eda_analysis
from .visualizations import generate_all_visualizations

__all__ = [
    "load_titanic_dataset",
    "get_raw_dataset_profile",
    "clean_titanic_dataset",
    "perform_eda_analysis",
    "generate_all_visualizations",
]
