# W1D4 — Exploratory Data Analysis (EDA): Titanic Passenger Dataset

## Overview

This activity implements an in-depth, rigorous Exploratory Data Analysis (EDA) on the real-world Titanic passenger dataset using **Pandas**, **NumPy**, **Matplotlib**, and **Seaborn**. The project follows modular software engineering standards, executing data loading, structural schema validation, missing-value auditing and conditioned imputation, duplicate feature profile analysis, feature transformation, linear correlation analysis, continuous versus discrete distribution plotting, systematic top-10 categorical frequency analyses, publication-quality visualization generation, and structured empirical observation formulation distinguishing correlation from causation.

---

## Learning Objectives

- Load and validate observational tabular datasets with strict schema and integrity validation.
- Execute and interpret core Pandas inspection operations: `df.describe()`, `df.info()`, `df.isnull().sum()`, `df.dtypes`, `df.shape`, and `df.duplicated().sum()`.
- Audit real-world data quality issues: severe missingness, structural patterns in recording, and duplicate feature profiles across recorded attributes.
- Implement justified, documented data-cleaning decisions:
  - Class- and sex-conditioned median age imputation avoiding uniform variance distortion.
  - Modal port imputation for sparse missing categorical values.
  - Retention of duplicate feature profiles justified by benchmark dataset omission of individual identifiers, avoiding arbitrary sample reduction.
  - Engineering domain indicators (`has_deck`, `age_was_missing`) and composite metrics (`family_size`, `is_alone`, `family_category`, `age_group`, `fare_band`).
- Distinguish between continuous numeric distributions (histograms with KDE), discrete numeric distributions (count-based bar charts), and categorical frequency distributions.
- Implement systematic top-10 categorical frequency analyses across all applicable categorical features.
- Generate publication-quality visualizations saved to disk: continuous distribution histograms, discrete count plots, an annotated Pearson correlation heatmap, and top-10 categorical count plots with survival overlays.
- Formulate five empirical observations grounded in verified statistics, separating each into measured finding, statistical significance/relevance, and limitations/possible interpretations.
- Synthesize findings into a concise, professional ~200-word EDA narrative (target 190–220 words).
- Execute reproducible Jupyter notebooks verifying zero execution errors.

---

## Scope Note on AI/ML Stack

The portal curriculum references the approved AI/ML technology stack: **Ollama, ChromaDB, LangChain, Haystack, and LlamaIndex**.

However, the W1D4 learning objectives focus exclusively on tabular Exploratory Data Analysis, Pandas data manipulation, statistical summaries, and visual analytics on structured data. The curriculum outlines no requirement for local LLM inference, vector database indexing, semantic embeddings, or retrieval-augmented generation (RAG) pipelines. To preserve repository cleanliness, adhere to minimal dependency principles, and avoid artificial bloat, these frameworks were intentionally not installed or mocked. The implementation remains 100% focused on core exploratory data science fundamentals.

---

## Project Structure

```text
weekly-activities/W1D4/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── titanic.csv
│   └── processed/
│       ├── titanic_cleaned.csv
│       ├── cleaning_summary.json
│       └── eda_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_eda_validation.txt
│   └── plots/
│       ├── correlation_heatmap.png
│       ├── count_age_group.png
│       ├── count_deck.png
│       ├── count_embarked.png
│       ├── count_family_category.png
│       ├── count_fare_band.png
│       ├── count_pclass.png
│       ├── count_sex.png
│       ├── count_survived.png
│       ├── count_who.png
│       ├── dist_age.png
│       ├── dist_family_size.png
│       ├── dist_fare.png
│       ├── dist_parch.png
│       └── dist_sibsp.png
├── notebooks/
│   ├── student_starter_exercise.ipynb
│   └── titanic_exploratory_data_analysis.ipynb
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── data_cleaning.py
    ├── eda_analysis.py
    ├── visualizations.py
    ├── data_validation.py
    └── main.py
```

---

## Dataset Description

The primary dataset is the benchmark Titanic passenger dataset from the public Seaborn-Data repository:  
`https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`

### Raw Passenger Schema (891 rows x 15 columns)

| Column Name | Raw Type | Clean Type | Missing Count | Missing (%) | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `survived` | int64 | int64 | 0 | 0.00% | Survival indicator (0 = Perished, 1 = Survived) |
| `pclass` | int64 | int64 | 0 | 0.00% | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `sex` | object (str) | object (str) | 0 | 0.00% | Biological sex ('male', 'female') |
| `age` | float64 | float64 | 177 | 19.87% | Passenger age in years |
| `sibsp` | int64 | int64 | 0 | 0.00% | Number of siblings / spouses aboard |
| `parch` | int64 | int64 | 0 | 0.00% | Number of parents / children aboard |
| `fare` | float64 | float64 | 0 | 0.00% | Passenger ticket fare ($) |
| `embarked` | object (str) | object (str) | 2 | 0.22% | Port of embarkation ('C', 'Q', 'S') |
| `class` | object (str) | object (str) | 0 | 0.00% | Ticket class name ('First', 'Second', 'Third') |
| `who` | object (str) | object (str) | 0 | 0.00% | Demographic cohort ('man', 'woman', 'child') |
| `adult_male`| bool | bool | 0 | 0.00% | Whether passenger was an adult male |
| `deck` | object (str) | object (str) | 688 | 77.22% | Cabin deck allocation ('A' through 'G') |
| `embark_town`| object (str) | object (str) | 2 | 0.22% | Embarkation city ('Cherbourg', 'Queenstown', 'Southampton') |
| `alive` | object (str) | object (str) | 0 | 0.00% | Survival status string ('yes', 'no') |
| `alone` | bool | bool | 0 | 0.00% | Whether passenger traveled without family |

---

## Data Cleaning & Transformation Decisions

1. **Duplicate Feature Profiles (107 records):**  
   The dataset omits unique identifiers (`PassengerId`, `Name`, `Ticket`). Lacking unique IDs, it cannot be determined with certainty whether these duplicate profiles represent distinct passengers who shared identical demographic and ticket attributes or duplicate recording entries. To avoid arbitrary row deletion, all 891 records were retained in the analysis and the limitation is documented.
2. **Missing `embarked` / `embark_town` Imputation (2 rows, 0.22%):**  
   Imputed using the empirical mode (`'S'` / `'Southampton'`).
3. **Conditioned `age` Imputation (177 rows, 19.87%):**  
   Rather than global mean or median substitution (which creates artificial variance spikes), missing ages were imputed using median ages conditioned on passenger class and sex:
   - Class 1: Female median = 35.0, Male median = 40.0
   - Class 2: Female median = 28.0, Male median = 30.0
   - Class 3: Female median = 21.5, Male median = 25.0  
   An indicator column `age_was_missing` (bool) was added to preserve imputation traceability.
4. **`deck` Structural Handling (688 rows missing, 77.22%):**  
   Because 77% of entries are absent, deleting rows would discard valuable sample records, and letter imputation would fabricate physical shipboard locations. An indicator flag `has_deck = deck.notna()` was created, and missing values in `deck_imputed` were assigned `'Unknown'`.
5. **Feature Engineering (8 Added Features):**  
   - `family_size = sibsp + parch + 1` (total family members aboard)
   - `is_alone = (family_size == 1)` (verification boolean)
   - `family_category = ['Solo', 'Small (2-4)', 'Large (5+)']`
   - `age_group = ['Child (0-12]', 'Teen (12-18]', 'Young Adult (18-35]', 'Middle Aged (35-60]', 'Senior (60-100]']` (mathematical intervals matching fractional ages)
   - `fare_band = ['Low', 'Medium-Low', 'Medium-High', 'High']` (audited quartile bins)
   - `has_deck = deck.notna()`
   - `deck_imputed = deck.fillna('Unknown')`
   - `age_was_missing = raw_age.isna()`

---

## Visualization Strategy

The visualization module systematically classifies features into appropriate plot types:

1. **Continuous Numeric Features (`age`, `fare`):**  
   Visualized using histogram distribution plots with Kernel Density Estimation (KDE) curves, sample mean lines, and sample median lines.
2. **Discrete Numeric Features (`sibsp`, `parch`, `family_size`):**  
   Visualized using discrete count-based bar charts with survival outcome hue overlays.
3. **Correlation Heatmap:**  
   Visualized using a 9x9 Pearson correlation matrix across numeric and boolean features with annotated correlation coefficients formatted to two decimal places.
4. **Top-10 Categorical Frequency Analyses:**  
   Implemented via a reusable function that calculates category frequencies via `value_counts()`, selects the top 10 most frequent categories (or all categories if $\le 10$), and displays readable count charts with survival overlays. Evaluated across: `pclass`, `sex`, `who`, `embark_town`, `deck_imputed`, `family_category`, `age_group`, `fare_band`, and `survived`.

---

## Key EDA Findings & The Five Observations

### Observation 1: Gender-Based Survival Rate Disparity
- **Measured Finding:** Female passengers exhibited a **74.20%** survival rate (233 survivors out of 314 records) compared to **18.89%** for male passengers (109 survivors out of 577 records). Among demographic cohorts categorized by `who`, adult men had the lowest observed survival rate at **16.39%** (88/537), while women had **75.65%** (205/271) and children had **59.04%** (49/83). Adult male status exhibits the strongest negative linear correlation with survival in the dataset ($r = -0.5571$).
- **Statistical Significance / Relevance:** The substantial difference of 55.31 percentage points between female and male survival rates indicates that gender is the strongest bivariate statistical predictor of survival outcome within this sample.
- **Limitations & Possible Interpretations:** While this empirical difference is commonly interpreted through external historical accounts of the 'women and children first' evacuation protocol, the dataset itself documents only demographic outcomes rather than crew instructions, lifeboat boarding logs, or individual evacuation decisions. Consequently, gender should be viewed as an observed statistical correlate rather than an isolated causal mechanism.

### Observation 2: Passenger Class and Ticket Fare Survival Gradients
- **Measured Finding:** Survival rates differed substantially across passenger classes: first-class passengers experienced a **62.96%** survival rate (136/216), second-class passengers achieved **47.28%** (87/184), and third-class passengers had **24.24%** (119/491). Ticket class (`pclass`) negatively correlates with survival ($r = -0.3385$), whereas ticket fare displays a positive correlation ($r = +0.2573$).
- **Statistical Significance / Relevance:** A monotonic relationship is observed between higher socioeconomic class indicators and higher sample survival proportions across all three passenger tiers.
- **Limitations & Possible Interpretations:** Although historical narratives frequently attribute this gradient to physical cabin proximity to the boat deck, warning delays, or gate barriers, the dataset records neither physical ship architecture, gate locations, nor evacuation timelines. Ticket class and fare serve as sample demographic proxies, and external architectural or logistical claims cannot be validated from these data alone.

### Observation 3: Extreme Fare Distribution Skewness and Zero-Fare Records
- **Measured Finding:** Ticket fare displays extreme positive skewness (skewness = **4.7873**; mean = **\$32.20** vs median = **\$14.45**; IQR = **\$7.91** to **\$31.00**; maximum = **\$512.33**). Exactly **15 passenger records** have a recorded fare of **\$0.00** across classes 1, 2, and 3 (5 in First, 6 in Second, 4 in Third; all male; 1 survivor out of 15, yielding a 6.67% survival rate).
- **Statistical Significance / Relevance:** The severe right-skewness demonstrates that standard parametric metrics like the sample mean are distorted by a small number of high-value tickets, making median values and quartile-based groupings far more reliable for descriptive modeling.
- **Limitations & Possible Interpretations:** The dataset contains no accompanying documentation explaining why 15 passenger records show a fare of zero. Without external archival manifests or ticketing records, it is impossible to determine whether these represent complimentary passes, non-paying personnel, or data-recording omissions.

### Observation 4: Non-Linear Relationship Between Family Size and Survival
- **Measured Finding:** Passengers recorded as traveling alone (`alone = True`) exhibited a **30.35%** survival rate (163/537) compared to **50.57%** (179/354) for those with family members aboard. When examined across engineered family size (`family_size = sibsp + parch + 1`), survival was **55.28%** for size 2, **57.84%** for size 3, and **72.41%** for size 4, but dropped sharply to **20.00%** for size 5, **13.64%** for size 6, and **0.00%** for sizes 7, 8, and 11.
- **Statistical Significance / Relevance:** The relationship between family size and survival outcome is non-linear and inverted U-shaped, with intermediate family counts (2 to 4 members) showing higher survival proportions than either solo passengers or large family units.
- **Limitations & Possible Interpretations:** The data describe household counts but do not record group cohesion, physical assistance, or muster dynamics during the disaster. While it is plausible that small groups aided one another and large groups faced muster challenges, such behavioral interpretations remain hypotheses that require external evidence.

### Observation 5: Cabin Deck Missingness and Observed Survival Disparities
- **Measured Finding:** The `deck` feature is missing in 688 of 891 records (**77.22%** missingness). Records with a documented cabin deck exhibited a **66.99%** survival rate (136/203) compared to **29.94%** (206/688) for records with unrecorded deck information. Furthermore, 175 of the 203 known deck entries (**86.21%**) were located in First Class.
- **Statistical Significance / Relevance:** Having a recorded cabin deck is strongly associated with higher passenger class and higher survival outcome within the dataset.
- **Limitations & Possible Interpretations:** The dataset provides no metadata regarding how cabin records were assembled, preserved, or lost. While the data show an empirical difference in survival between recorded and unrecorded deck entries, the missingness mechanism cannot be definitively classified as MNAR or attributed to specific historical preservation practices without external archival confirmation.

---

## EDA Narrative (~200 Words)

> The raw Titanic passenger dataset records 891 individuals across 15 demographic, ticket, and survival features, expanding to 23 columns upon feature engineering. Exploratory data analysis reveals an overall survival rate of 38.38% (342 survivors), characterized by pronounced socioeconomic and demographic disparities. Female passengers exhibited an observed survival rate of 74.20% compared to 18.89% for male passengers, while first-class passengers experienced 62.96% survival versus 24.24% for third-class passengers. Small family units of 2 to 4 members demonstrated survival rates exceeding 55%, contrasting sharply with solo travelers (30.35%) and large families with 5 or more members (below 21%).
>
> Data quality assessment identifies significant recording challenges: cabin deck is missing in 77.22% of records (688 rows), exhibiting survival differences between documented (66.99%) and undocumented (29.94%) cabins, while age is missing across 19.87% of observations (177 rows). Ticket fare exhibits severe positive skewness (4.79, reaching $512.33) and contains 15 zero-fare records across all three passenger tiers. Furthermore, 107 records share identical feature profiles; lacking individual passenger names or ticket serials, these cannot be conclusively verified as distinct travelers or clerical duplicates, prompting full retention. Data cleaning incorporates (pclass, sex) conditional median age imputation and modal port filling. Analytical limitations include unrecorded evacuation procedures, lifeboat assignments, and inability to establish causal mechanisms from observational passenger records.
>
> *(Word Count: Exactly 211 words)*

---

## Visualization Outputs (`evidence/plots/`)

| File Name | Chart Type | Dimensions / Features Plotted |
| :--- | :--- | :--- |
| `dist_age.png` | Continuous Histogram + KDE | Continuous distribution of Passenger Age (Years) with mean and median markers |
| `dist_fare.png` | Continuous Histogram + KDE | Continuous distribution of Ticket Fare ($) demonstrating extreme positive skewness |
| `dist_sibsp.png` | Discrete Countplot with Hue | Discrete distribution of Siblings / Spouses Aboard broken down by survival |
| `dist_parch.png` | Discrete Countplot with Hue | Discrete distribution of Parents / Children Aboard broken down by survival |
| `dist_family_size.png` | Discrete Countplot with Hue | Discrete distribution of Total Family Size (SibSp + Parch + 1) by survival |
| `correlation_heatmap.png` | Annotated Heatmap | 9x9 Pearson correlation matrix across numeric and boolean features |
| `count_pclass.png` | Top-10 Categorical Countplot | Ticket Class (Pclass) count broken down by survival (all 3 categories) |
| `count_sex.png` | Top-10 Categorical Countplot | Biological Sex count broken down by survival (all 2 categories) |
| `count_who.png` | Top-10 Categorical Countplot | Demographic Cohorts ('man', 'woman', 'child') by survival (all 3 categories) |
| `count_embarked.png` | Top-10 Categorical Countplot | Port of Embarkation count broken down by survival (all 3 categories) |
| `count_deck.png` | Top-10 Categorical Countplot | Cabin Deck Allocation count broken down by survival (top 8 categories) |
| `count_family_category.png` | Top-10 Categorical Countplot | Binned Family Cohorts (Solo, Small, Large) by survival (all 3 categories) |
| `count_age_group.png` | Top-10 Categorical Countplot | Life-Stage Age Cohorts count broken down by survival (all 5 categories) |
| `count_fare_band.png` | Top-10 Categorical Countplot | Quartile Ticket Fare Bands count broken down by survival (all 4 categories) |
| `count_survived.png` | Annotated Bar Chart | Overall Passenger Survival breakdown with counts and percentages |

---

## Setup & Execution Commands

### Environment Activation
From the repository root:
```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies
```powershell
pip install -r weekly-activities/W1D4/requirements.txt
```

### Run the EDA Pipeline
```powershell
cd weekly-activities/W1D4
python src/main.py
```

### Run the Automated Validation Suite
```powershell
cd weekly-activities/W1D4
python src/data_validation.py
```

---

## Evidence Inventory

- [evidence/01_pipeline_execution.txt](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/evidence/01_pipeline_execution.txt): Complete console log of `src/main.py` execution with execution metadata header.
- [evidence/02_eda_validation.txt](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/evidence/02_eda_validation.txt): Complete console log of `src/data_validation.py` running all 35 validation tests across all 4 categories.
- [evidence/plots/](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/evidence/plots): Directory containing all 15 publication-grade visual evidence PNG files.
- [data/processed/titanic_cleaned.csv](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/data/processed/titanic_cleaned.csv): Cleaned 891-row tabular dataset with 8 engineered features.
- [data/processed/cleaning_summary.json](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/data/processed/cleaning_summary.json): Audited cleaning decision and metadata report.
- [data/processed/eda_summary.json](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/data/processed/eda_summary.json): Complete EDA descriptive statistics, correlations, top-10 categorical breakdowns, observations, and narrative.
- [notebooks/titanic_exploratory_data_analysis.ipynb](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/notebooks/titanic_exploratory_data_analysis.ipynb): Primary executed Jupyter notebook (22 cells, 13 code cells, sequential execution counts 1–13, zero errors).
- [notebooks/student_starter_exercise.ipynb](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-dhanush/weekly-activities/W1D4/notebooks/student_starter_exercise.ipynb): Executed companion notebook preserving the portal student starter exercise (11 cells, 5 code cells, sequential execution counts 1–5, zero errors).
