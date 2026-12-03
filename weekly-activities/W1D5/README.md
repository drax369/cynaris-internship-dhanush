# W1D5 — Data Visualisation: Matplotlib & Seaborn (Wine Recognition Dataset)

## Overview

This project implements a complete, modular, and reproducible exploratory data visualization pipeline for the **Wine Recognition benchmark dataset** using **Matplotlib** and **Seaborn**. Developed for Week 1 Day 5 of the Cynaris Solutions AI/ML Internship, this repository demonstrates practical mastery of scientific visualization techniques, publication-quality chart formatting, statistical correlation analysis, and evidence-grounded interpretation across multidimensional tabular data.

The project also preserves and documents the portal playground's canonical neural network training simulation exercise in a dedicated companion notebook.

---

## Learning Objectives

- Load bundled scientific tabular datasets without external network requests using `sklearn.datasets.load_wine(as_frame=True)`.
- Profile dataset dimensions, missing-value profiles, and target class distributions.
- Implement reusable, modular **Matplotlib** visualizations:
  - Single continuous feature distribution histogram with Kernel Density Estimation (KDE), mean, median, and standard deviation bounds.
  - Multi-panel numerical feature distributions using `plt.subplots()`.
  - Class-separated bivariate scatter plots with custom markers, colors, and legends.
  - Annotated scatter plots highlighting class clusters and descriptive ranges.
- Implement reusable, modular **Seaborn** visualizations:
  - Target class frequency count plots with inline counts and percentages.
  - Complete 13x13 Pearson correlation matrix heatmap with annotated correlation coefficients.
  - Multi-feature box plots displaying median, interquartile range (IQR), and outliers across wine classes.
  - Multi-feature violin plots illustrating kernel density shapes and multimodal distributions across wine classes.
  - Informative 4-feature pair plot subset colored by wine class.
  - Standardized Z-score class profile comparison bar chart.
- Formulate five empirical observations grounded in statistical evidence, separating measured finding, supporting numerical evidence, data-supported interpretation, and analytical limitations.
- Preserve the exact portal playground training simulation exercise in an executed companion notebook.
- Automate complete quality validation across dataset integrity, statistical metrics, Pillow-verified visual artifacts, and executed Jupyter notebooks.

---

## Scope Note on AI/ML Technology Stack

The internship portal outlines an approved AI/ML technology stack: **Ollama, ChromaDB, LangChain, Haystack, and LlamaIndex**.

However, the W1D5 activity focuses strictly on exploratory tabular data visualization, Matplotlib/Seaborn graphic design, and descriptive statistical analysis on tabular benchmark data. In accordance with lean engineering principles and minimal dependency hygiene, local LLMs, vector stores, and RAG pipelines were intentionally omitted from this activity. The environment maintains a focused dependency profile centered on data science fundamentals.

---

## Project Structure

```text
weekly-activities/W1D5/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── wine.csv
│   └── processed/
│       └── visualization_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_visualization_validation.txt
│   └── plots/
│       ├── matplotlib_annotated_scatter.png
│       ├── matplotlib_feature_distribution.png
│       ├── matplotlib_multipanel_distributions.png
│       ├── matplotlib_scatter_class_separation.png
│       ├── seaborn_class_countplot.png
│       ├── seaborn_class_mean_profiles.png
│       ├── seaborn_correlation_heatmap.png
│       ├── seaborn_feature_boxplots.png
│       ├── seaborn_feature_violinplots.png
│       ├── seaborn_pairplot_subset.png
│       └── training_curves.png
├── notebooks/
│   ├── training_visualization_starter.ipynb
│   └── wine_data_visualization.ipynb
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── data_validation.py
    ├── main.py
    ├── visualization_analysis.py
    └── visualizations.py
```

---

## Dataset Description

The primary dataset is the classic **Wine Recognition Dataset** sourced from the UCI Machine Learning Repository and bundled inside scikit-learn (`sklearn.datasets.load_wine(as_frame=True)`). 

### Historical Context vs. Dataset Labels
The dataset's historical documentation describes wines derived from three cultivars grown in the same region in Italy. However, the dataset itself identifies the target classes simply as `class_0`, `class_1`, and `class_2` without recording specific grape variety names or cultivars. The dataset metadata available through scikit-learn does not specify measurement units for these numerical attributes.

### Dataset Dimensions: 178 rows $\times$ 15 columns
- **13 Numerical Features (`float64`):**
  1. `alcohol`: Alcohol measurement.
  2. `malic_acid`: Malic acid measurement.
  3. `ash`: Ash measurement.
  4. `alcalinity_of_ash`: Alcalinity of ash measurement.
  5. `magnesium`: Magnesium measurement.
  6. `total_phenols`: Total phenolic compounds measurement.
  7. `flavanoids`: Flavanoids measurement.
  8. `nonflavanoid_phenols`: Non-flavanoid phenolic compounds measurement.
  9. `proanthocyanins`: Proanthocyanin measurement.
  10. `color_intensity`: Color intensity measurement.
  11. `hue`: Hue measurement.
  12. `od280/od315_of_diluted_wines`: Protein-absorption dilution ratio OD280/OD315.
  13. `proline`: Proline measurement.
- **Target Column:** `target` (`int64`, values 0, 1, 2).
- **Class Label Column:** `target_name` (`object`/`str`, values `'class_0'`, `'class_1'`, `'class_2'`).
- **Missing Values:** Zero null values across all 15 columns.
- **Class Distribution:**
  - `class_0`: 59 samples (33.15%)
  - `class_1`: 71 samples (39.89%)
  - `class_2`: 48 samples (26.97%)

---

## Visualization Techniques

### A. Matplotlib Techniques
- **Statistical Reference Markers:** Single feature distribution histogram with probability density normalization, Gaussian KDE line overlay, mean line, median line, and $\pm 1$ standard deviation shaded band.
- **Multi-Panel Grid Geometry:** Coordinated $2 \times 3$ subplot array using `plt.subplots(2, 3, figsize=(15, 9))` displaying distributions across 6 chemical features with customized color palettes, individual titles, clean axis labels, and gridlines.
- **Bivariate Grouping:** Class-separated scatter plots utilizing unique geometric markers (circles for `class_0`, squares for `class_1`, triangles for `class_2`) and contrasting hex colors with edge borders.
- **Visual Callout Annotations:** `ax.annotate()` utilizing customized bounding boxes (`boxstyle="round,pad=0.4"`) and directional arrows (`arrowprops`) highlighting distinct chemical clusters and descriptive boundaries.

### B. Seaborn Techniques
- **Annotated Count Plots:** `sns.countplot()` with customized palette and direct bar patch text annotations displaying both sample frequencies and percentages.
- **Correlation Heatmap:** `sns.heatmap()` displaying the 13x13 Pearson correlation matrix with coolwarm diverging colormap, numerical coefficient annotations formatted to two decimals, and diagonal alignment.
- **Distributional Aggregations:** `sns.boxplot()` combined with translucent `sns.stripplot()` jitter overlays to show both summary quartiles and raw underlying data points across wine classes.
- **Kernel Density Estimations:** `sns.violinplot()` with inner quartile markings illustrating multimodal distribution contours across wine classes.
- **Multivariate Pair Plot:** `sns.pairplot()` with an informative 4-feature subset (`alcohol`, `flavanoids`, `color_intensity`, `proline`), avoiding visual clutter while illustrating multivariate distributions across wine classes.
- **Standardized Profile Benchmarking:** `sns.barplot()` plotting mean Z-scores across features to compare wine class deviations from overall sample averages.

---

## Visualization Inventory (`evidence/plots/`)

| Filename | Library | Plot Description |
| :--- | :--- | :--- |
| `matplotlib_feature_distribution.png` | Matplotlib | Single-feature histogram of alcohol with KDE, mean, median, and $\pm 1$ std dev bounds |
| `matplotlib_multipanel_distributions.png` | Matplotlib | 2x3 multi-panel grid showing distributions of alcohol, malic acid, flavanoids, color, hue, proline |
| `matplotlib_scatter_class_separation.png` | Matplotlib | Bivariate scatter plot of flavanoids vs proline with distinct wine class markers and legend |
| `matplotlib_annotated_scatter.png` | Matplotlib | Alcohol vs color intensity scatter plot with callout annotations highlighting class clusters |
| `seaborn_class_countplot.png` | Seaborn | Target class distribution count plot with inline sample count and percentage annotations |
| `seaborn_correlation_heatmap.png` | Seaborn | Annotated 13x13 Pearson correlation matrix heatmap formatted to two decimal places |
| `seaborn_feature_boxplots.png` | Seaborn | 2x2 box plots with stripplot jitter for flavanoids, proline, color intensity, and alcohol |
| `seaborn_feature_violinplots.png` | Seaborn | Multi-panel violin plots showing kernel densities for flavanoids, OD280/OD315, and total phenols |
| `seaborn_pairplot_subset.png` | Seaborn | 4-feature pair plot grid (alcohol, flavanoids, color, proline) colored by wine class |
| `seaborn_class_mean_profiles.png` | Seaborn | Grouped bar chart comparing standardized mean Z-scores across wine classes |
| `training_curves.png` | Matplotlib | Dual-panel training/validation loss and accuracy dashboard from portal starter exercise |

---

## Key Findings & The Five Observations

### Observation 1: Flavanoids Distribution Differences Across Wine Classes
- **Measured Finding:** Flavanoid measurements show substantial distribution differences across the three wine classes, with Class 0 exhibiting the highest values and Class 2 showing the lowest values, while Class 1 displays intermediate values that partially overlap both classes.
- **Supporting Numerical Evidence:** Class 0 has a mean flavanoids value of 2.98 (std: 0.40, range: 2.19 to 3.93). Class 1 has a mean of 2.08 (std: 0.71, range: 0.57 to 5.08). Class 2 has a mean of 0.78 (std: 0.29, range: 0.34 to 1.57). While the interquartile ranges of Class 0 (2.68 to 3.24) and Class 2 (0.58 to 0.96) are distinct, Class 1 spans a broad range that overlaps both.
- **Data-Supported Interpretation:** The measured flavanoid levels provide strong group-level contrast between Class 0 and Class 2 in this sample. However, the wide dispersion of Class 1 indicates that flavanoids alone do not provide complete boundary separation across all three classes simultaneously.
- **Analytical Limitations:** These numerical values are observational measurements from 178 bottled samples from a single region. The dataset metadata available through scikit-learn does not specify measurement units for these numerical attributes. Furthermore, the dataset does not provide records on grape skin maceration or processing methods.

---

### Observation 2: Positive Linear Association Between Total Phenols and Flavanoids
- **Measured Finding:** Total phenols and flavanoids exhibit a strong positive linear correlation across the 178 wine samples, representing the highest bivariate correlation among all feature pairs in the dataset.
- **Supporting Numerical Evidence:** The Pearson correlation coefficient between total_phenols and flavanoids is $r = +0.8646$ (sample size $n = 178$). In addition, flavanoids correlate positively with od280/od315_of_diluted_wines ($r = +0.7872$) and proanthocyanins ($r = +0.6527$), while total phenols correlate with od280/od315_of_diluted_wines at $r = +0.6999$.
- **Data-Supported Interpretation:** The strong positive correlation indicates that samples with higher total_phenols measurements also tend to have higher flavanoids measurements. This describes an association in the observed dataset and does not establish a causal relationship.
- **Analytical Limitations:** Bivariate correlation measures linear association only and cannot determine whether one compound regulates another. Furthermore, high collinearity ($r > 0.85$) means these two features share substantial common variance, which may affect coefficient stability in linear modeling.

---

### Observation 3: Proline Measurement Differences Across Wine Classes
- **Measured Finding:** Class 0 displays substantially higher average proline values compared to Class 1 and Class 2, though Class 1 and Class 2 show overlapping proline distributions.
- **Supporting Numerical Evidence:** Class 0 exhibits a mean proline value of 1115.71 (std: 221.52, range: 680.0 to 1680.0). In comparison, Class 1 has a mean of 519.51 (std: 157.21, range: 278.0 to 985.0) and Class 2 has a mean of 629.90 (std: 115.10, range: 415.0 to 880.0). Proline also exhibits a moderate positive correlation with alcohol ($r = +0.6437$).
- **Data-Supported Interpretation:** Class 0 exhibits a substantially higher mean proline measurement than Classes 1 and 2. However, the observed ranges overlap, so proline alone does not provide complete separation between these groups.
- **Analytical Limitations:** The dataset does not record viticultural factors such as vineyard fertilization, vine water status, or fermentation parameters. Consequently, the observed proline differences cannot be definitively assigned to genetic factors versus environmental or vinification conditions.

---

### Observation 4: Negative Linear Association Between Color Intensity and Hue
- **Measured Finding:** Color intensity and hue show a moderate negative linear correlation across the dataset, with Class 2 samples characterized by higher color intensity and lower hue values compared to Class 1.
- **Supporting Numerical Evidence:** The Pearson correlation coefficient between color_intensity and hue is $r = -0.5218$ across all 178 samples. Class 2 exhibits the highest mean color intensity of 7.40 (std: 2.31, range: 3.08 to 13.00) and the lowest mean hue of 0.68 (std: 0.11). Conversely, Class 1 exhibits a lower mean color intensity of 3.09 (std: 0.92) and a higher mean hue of 1.06 (std: 0.20). Malic acid also correlates negatively with hue at $r = -0.5613$.
- **Data-Supported Interpretation:** The inverse relationship indicates that samples with greater color intensity generally register lower hue values. This contrast is particularly evident when comparing Class 2 and Class 1, reflecting distinct optical absorbance characteristics between these groups.
- **Analytical Limitations:** Optical absorbance and color metrics in wine are influenced by sample age, bottle storage temperature, and dissolved oxygen exposure. The dataset contains no records of sample vintage, storage duration, or measurement conditions.

---

### Observation 5: Alcohol, Ash Alkalinity, and Color Intensity Differences Across Wine Classes
- **Measured Finding:** Class 1 is characterized by lower mean alcohol content and lower mean color intensity, along with a mean ash alkalinity that is higher than Class 0 but lower than Class 2.
- **Supporting Numerical Evidence:** Class 1 has a mean alcohol value of 12.28 (std: 0.54), compared to 13.74 (std: 0.46) for Class 0 and 13.15 (std: 0.53) for Class 2. Class 1 also has the lowest mean color intensity of 3.09 (std: 0.92) and a mean alcalinity_of_ash of 20.24 (std: 3.35), compared to 17.04 (std: 2.55) for Class 0 and 21.42 (std: 2.26) for Class 2.
- **Data-Supported Interpretation:** Class 1 has higher mean ash alkalinity (20.24) than Class 0 (17.04), but lower mean ash alkalinity than Class 2 (21.42). Combined with lower alcohol and lower color intensity, this provides a descriptive multivariate chemical profile distinguishing Class 1 within this dataset.
- **Analytical Limitations:** Because the dataset lacks information on grape harvest maturity, sugar levels at harvest, or vinification techniques, these chemical differences cannot be attributed to specific winemaking decisions or growing conditions.

---

## Execution Instructions

### 1. Environment Setup
Activate the internship virtual environment from the repository root:
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run the Main Visualization Pipeline
```powershell
cd weekly-activities/W1D5
python src/main.py
```

### 3. Run the Automated Test Validation Suite
```powershell
cd weekly-activities/W1D5
python src/data_validation.py
```

---

## Evidence Inventory

- [evidence/01_pipeline_execution.txt](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/evidence/01_pipeline_execution.txt): Complete console log of `src/main.py` execution including dataset loading, correlation analysis, plot generation, and observations.
- [evidence/02_visualization_validation.txt](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/evidence/02_visualization_validation.txt): Complete console log of `src/data_validation.py` running all 26 automated validation checks.
- [evidence/plots/](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/evidence/plots): Directory containing all 11 verified high-resolution PNG image artifacts.
- [data/raw/wine.csv](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/data/raw/wine.csv): Reproducible 178-row by 15-column dataset.
- [data/processed/visualization_summary.json](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/data/processed/visualization_summary.json): Complete statistical analysis and five structured observations.
- [notebooks/wine_data_visualization.ipynb](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/notebooks/wine_data_visualization.ipynb): Primary executed Jupyter notebook (18 cells, 11 code cells, sequential execution counts 1–11, zero errors).
- [notebooks/training_visualization_starter.ipynb](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D5/notebooks/training_visualization_starter.ipynb): Executed companion notebook preserving the portal training simulation exercise (5 cells, 1 code cell, zero errors).

---

## Analytical Limitations

1. **Regional Single-Origin Sample:** The dataset contains 178 wine samples originating from a single region in Italy. The empirical chemical distributions may vary in wines produced under differing soil chemistries, rainfall levels, and global latitudes.
2. **Observational Confounding:** All statistical relationships describe observational correlations rather than biochemical causal mechanisms.
3. **Absence of Viticultural Metadata and Units:** Key variables including vintage year, vineyard sun orientation, clone rootstocks, irrigation status, and fermentation temperature were not recorded in the benchmark dataset. The dataset metadata available through scikit-learn does not specify measurement units for these numerical attributes.
