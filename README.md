# Auto Feature Lab

Auto Feature Lab is an interactive Streamlit application for preparing machine-learning datasets. It combines data cleaning, feature construction, feature extraction, feature transformation, and feature selection in a single workspace.

## Features

### Data Cleaning
- Identify and remove duplicate rows
- Inspect missing values
- Fill missing values using mean, median, mode, or a constant
- Drop rows containing missing values
- Remove selected columns

### Feature Construction
- Create sum, difference, product, and ratio features
- Generate polynomial features
- Extract year, month, day, weekday, and quarter from dates
- Create character, word, and uppercase character counts for text columns

### Feature Extraction
- Extract principal components with PCA
- Create K-Means cluster IDs

### Feature Transformation
- Label encoding
- One-hot encoding
- Standard scaling
- Min-Max scaling
- Robust scaling
- Log1p transformation
- Numeric binning
- IQR-based outlier capping and row removal

### Feature Selection
- Variance threshold
- Correlation with the target
- Mutual information
- ANOVA F-test
- Chi-square test
- Removal of highly correlated features

The application also provides:
- Dataset row and column counts
- Missing-value and duplicate-row summaries
- Original and engineered data previews
- Downloadable engineered datasets
- Downloadable selected-feature datasets

## Technology

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Fancyimpute

## Project Structure

```text
app.py                 Streamlit application and page layout
feature_engineering.py All feature-engineering stages
helpers.py             Existing data analysis and feature-selection helpers
requirements.txt       Python dependencies
README.md              Project documentation
```

## Requirements

- Python 3.10 or newer is recommended
- A browser with access to the local Streamlit server

## Installation

From a terminal in the project directory:

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, use:

```powershell
.\myenv\Scripts\activate.bat
```

## Run the Application

```powershell
streamlit run app.py
```

Open the URL shown by Streamlit, normally:

```text
http://localhost:8501
```

## Usage

1. Start the application.
2. Upload a CSV file.
3. Review the dataset summary and preview.
4. Use **Data Cleaning** to handle missing or duplicate data.
5. Use **Feature Construction** to create new features.
6. Use **Feature Extraction** for PCA or clustering features.
7. Use **Feature Transformation** for encoding and scaling.
8. Select a target column and use **Feature Selection** to rank or remove features.
9. Download the engineered dataset or selected features as CSV.

## Notes

- Empty or invalid CSV files are handled with a visible warning.
- Numeric transformations skip unsupported values where appropriate.
- Feature extraction and supervised feature selection work only with compatible numeric data.
- Selecting a target column is required for supervised feature-selection methods.
