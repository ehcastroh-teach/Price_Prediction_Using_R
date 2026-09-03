# Price Prediction Using R

A working R project that shows how macroeconomic indicators from the U.S. Census Bureau and Federal Reserve can extend the Ames Housing dataset beyond its standard micro-predictors (square footage, bathrooms, etc.) to predict quarterly home sale prices. The project tests seven regression and machine learning methods alongside five time series models, making it a practical reference for comparing predictive approaches on the same target variable.

---

## Learning Objectives

- Collect, clean, and merge external macroeconomic data with a structured tabular dataset
- Convert between monthly and quarterly time granularities in R
- Apply and compare regularized regression methods (Ridge, LASSO) against tree-based and deep learning baselines
- Fit and evaluate classical time series models (Linear Trend, Random Walk, AR, ARIMA, SARIMA) on housing price data
- Interpret out-of-sample R-squared (OSR2) and understand why in-sample fit does not predict generalization

---

## Data / File Dictionary

| File | Role | Description |
|---|---|---|
| `clean_ames.R` | Step 1: Data Cleaning | Reads `qtr_ames.csv`, converts monthly sale records to quarterly average prices per year, writes `Ames Quarterly Responses.csv` |
| `var_per_to_qtr.R` | Step 1: Data Cleaning | Converts multiple macroeconomic CSVs from varying periodicities (monthly and quarterly) into a unified quarterly format across 12 economic categories |
| `stitch.R` | Step 1: Data Cleaning | Merges all CSVs in a directory into a single monthly data frame; also converts quarterly FRED series to monthly by repeating values |
| `utils.R` | Shared Utilities | Defines the `Month_to_Quarter()` helper function used across cleaning scripts; source this file before calling the function |
| `combine_macro_data.R` | Step 1: Data Cleaning | Reads all `*.csv` files in the working directory and column-binds them into `Ames Macro Monthly Predictors.csv` |
| `EDA.Rmd` | Step 2: EDA | Exploratory scatter plots and histograms comparing pairs of macroeconomic variables |
| `eda_house_prices.R` | Step 2: EDA | Exploratory data analysis on the merged macroeconomic and Ames response data |
| `time_dependence.R` | Step 3: Time Series | Plots variable changes over time, fits a Linear Trend Model and a Random Walk Model, compares them side-by-side using `gridExtra` |
| `ts_predicting_house_prices.R` | Step 3 + Modeling | Full ML pipeline: naive linear regression, common sense LM, Ridge, LASSO, Forward Stepwise, Random Forest, and a deep learning baseline via h2o |
| `timeseries.Rmd` | Step 3: Time Series | Converts monthly Ames prices to quarterly, fits ARIMA and SARIMA models using the `forecast` package |
| `ames_ml_analysis.R` | Modeling (reference) | Earlier exploratory ML analysis on letter-recognition data; kept as a reference for model evaluation patterns (OSR2, confusion matrices) |

---

## Workflow Diagram

```
Raw Data Sources
(FRED, Census Bureau, Ames Dataset)
         |
         v
[Step 1: Data Cleaning]
  clean_ames.R          <- converts Ames monthly sales to quarterly
  var_per_to_qtr.R      <- unifies macro data to quarterly cadence
  combine_macro_data.R  <- merges all CSVs into one predictor table
  stitch.R              <- alternative merge path / monthly handling
  utils.R               <- Month_to_Quarter() shared helper
         |
         v
[Step 2: Exploratory Data Analysis]
  EDA.Rmd               <- scatter plots of macro variable pairs
  eda_house_prices.R    <- merged dataset EDA
         |
         v
[Step 3: Modeling]
  ts_predicting_house_prices.R  <- Ridge, LASSO, RF, Deep Learning
  time_dependence.R             <- Linear Trend, Random Walk
  timeseries.Rmd                <- ARIMA, SARIMA
```

---

## Step-by-Step Walkthrough

### Step 1: Data Cleaning

**Why this is the hardest step.** Macroeconomic data from FRED and the U.S. Census is collected at different frequencies - some series are monthly, others quarterly. Before any model can run, everything must land on the same time axis.

`var_per_to_qtr.R` handles the bulk of this: it reads 60+ individual CSV files (one per economic indicator) and passes monthly ones through `Month_to_Quarter()` to average each trio of months into a quarter. Quarterly series are read directly. The result is 12 grouped output files (e.g., `Quarterly Wholesale Trade.csv`, `Quarterly New Residential Construction.csv`) plus a final merged `Macroeconomic Indicators.csv`.

`clean_ames.R` handles the Ames response side: it reads the raw Ames dataset, groups sale records by year and quarter using `dplyr`, and computes the mean `SalePrice` per quarter. This produces the quarterly response vector that the regression and time series models predict.

`utils.R` defines `Month_to_Quarter()` once so it does not need to be copied into every script. Source it at the top of any script that needs it: `source("utils.R")`.

`combine_macro_data.R` reads all `*.csv` files in the current directory and column-binds them. Run it from a directory containing only the macro predictor CSVs to avoid accidentally including unrelated files.

### Step 2: Exploratory Data Analysis

`EDA.Rmd` visualizes pairwise relationships among the macro predictors using `ggplot2` scatter plots. The goal is to identify collinear predictors (e.g., Construction Spending Residential and Building Materials Dealers) before fitting models, since both Ridge and LASSO handle multicollinearity differently.

`eda_house_prices.R` examines the merged dataset. Check the distribution of `LogSalePrice` - the project log-transforms the response to make high-priced homes contribute proportionally, not dominantly, to regression error.

### Step 3: Modeling

**Why two modeling tracks?** The macro predictors are measured at the population level - they describe economic conditions in Ames broadly, not characteristics of individual houses. That means the project is actually predicting aggregate quarterly price levels from aggregate economic signals - a time series problem as much as a cross-sectional one. Running both tracks makes the comparison honest.

**ML track (`ts_predicting_house_prices.R`):**

Train data covers 2006-2008 (36 monthly observations aggregated to quarters). Test data covers 2009-2010 (20 months). The split is chronological - not random - because random splits would leak future information into training.

- Naive Linear Regression: fits all predictors including polynomial expansions via `poly()`. Achieves high in-sample R2 but overfits severely.
- Common Sense LM: uses raw predictors without polynomial terms. A better regularization baseline.
- Ridge (`alpha=0` in `glmnet`): penalizes all coefficients toward zero but retains all predictors. `cv.glmnet` selects lambda by cross-validation. Ridge performs best when many predictors are informative.
- LASSO (`alpha=1`): sets some coefficients exactly to zero, effectively doing variable selection. The number of non-zero coefficients is controlled by the `lambda.1se` rule.
- Forward Stepwise: starts from an intercept-only model and greedily adds predictors. The `step()` call limits to 25 steps to avoid overfitting.
- Random Forest: ensemble of 500 decision trees. The `do.trace=FALSE` flag suppresses per-tree progress output. Variable importance is available via `varImpPlot()` if called on the fitted model.
- Deep Learning (h2o): two hidden layers of 10 neurons each, 20 epochs. `h2o.init()` must be called before creating any `h2o` data frames.

**Time series track (`time_dependence.R`, `timeseries.Rmd`):**

`time_dependence.R` fits two baselines. The Linear Trend Model regresses `SalePrice ~ TimePeriod` - a straight line through time. The Random Walk model uses yesterday's price as today's forecast (lag-1 predictor). Both are plotted side-by-side using `gridExtra::grid.arrange()`.

`timeseries.Rmd` uses `auto.arima()` from the `forecast` package to select ARIMA orders automatically, then fits a manual ARIMA(1,1,7) and SARIMA(1,1,7)(1,1,7)[12] for comparison. The holdout set covers the final 8 quarters.

### Results Summary

All macro-predictor models underperform the standard micro-predictor Ames baseline. The key finding: the 60+ macroeconomic series, while economically meaningful, do not carry enough Ames-specific signal to outperform house-level features (square footage, neighborhood, quality rating). Random Forest is the only ML model with positive test OSR2. Among time series models, ARIMA(1,1,7) produces the most visually plausible forecasts but is still limited by the short time series (20 quarters of training data).

---

## How to Run

```r
# 1. Set your working directory to the repo root
setwd("/path/to/Price_Prediction_Using_R")

# 2. Install dependencies (run once)
install.packages(c("tidyverse", "stringr", "glmnet", "pls", "leaps",
                   "randomForest", "caret", "h2o", "dplyr", "ggplot2",
                   "GGally", "plotly", "reshape2", "ggfortify", "lubridate",
                   "xts", "KFAS", "gridExtra", "forecast", "tseries"))

# 3. Data cleaning (run in order)
source("utils.R")           # load shared helpers first
source("clean_ames.R")      # produces: Ames Quarterly Responses.csv
source("var_per_to_qtr.R")  # produces: Macroeconomic Indicators.csv
                             # (requires all raw macro CSVs in working directory)

# 4. EDA
# Knit EDA.Rmd from RStudio, or source eda_house_prices.R

# 5. Modeling
source("ts_predicting_house_prices.R")  # ML methods
source("time_dependence.R")             # Time series baselines
# Knit timeseries.Rmd for ARIMA/SARIMA
```

**Note on data availability:** The raw macroeconomic CSVs required by `var_per_to_qtr.R` and `combine_macro_data.R` are not included in this repository. They were sourced from the U.S. Census Bureau (retail and construction series) and the Federal Reserve Economic Data (FRED) portal at `https://fred.stlouisfed.org`, filtered for Ames, Iowa with quarterly granularity. The processed outputs (`Macroeconomic Indicators.csv`, `Ames Quarterly Responses.csv`) are also not included because of file size. To reproduce from scratch, download the relevant FRED series for Story County, Iowa for the period 2006-2010.

---

## Key Concepts Glossary

**Out-of-sample R-squared (OSR2):** A measure of how well a model predicts on data it was not trained on. Defined as `1 - SSE/SST` where SST uses the training mean as the baseline. A negative value means the model does worse than simply predicting the training mean.

**Regularization (Ridge / LASSO):** A technique that adds a penalty term to the loss function to discourage large coefficients. Ridge penalizes the sum of squared coefficients; LASSO penalizes the sum of absolute values. LASSO produces sparse solutions; Ridge does not.

**Macroeconomic indicator:** A statistical measure that reflects economic activity at a regional or national scale - examples here include quarterly retail trade figures, construction spending, and homeownership vacancy rates from U.S. government data sources.

**Temporal data leakage:** The error of including future information in a model's training set. For time series data, train/test splits must respect chronological order - shuffled splits are invalid.

**ARIMA(p, d, q):** Autoregressive Integrated Moving Average. `p` is the number of autoregressive lags, `d` is the degree of differencing (applied to remove trends), `q` is the number of moving average terms.

**SARIMA(p, d, q)(P, D, Q)[m]:** Seasonal extension of ARIMA. Uppercase terms model seasonal patterns at period `m`. Here `m=12` reflects monthly seasonality in quarterly-aligned data.

**Random Walk:** A time series model where the next observation equals the current observation plus random noise. Surprisingly competitive as a baseline for short financial series.

**Lambda (regularization):** The strength of the penalty in Ridge/LASSO. Selected by cross-validation (`cv.glmnet`). `lambda.1se` chooses the largest lambda within one standard error of the minimum cross-validation error, preferring sparser models.

**h2o:** An open-source distributed machine learning platform with an R API. Used here for the deep learning baseline. Requires Java and initialization via `h2o.init()` before any data can be loaded.

**Quarterly average:** Each quarterly price observation in this project is the mean `SalePrice` across all Ames home sales recorded in that quarter, not a single transaction price.

---

## Further Reading

- *Introduction to Statistical Learning with Applications in R* (ISLR) - regression and regularization foundations
- *Forecasting: Principles and Practice* (Hyndman and Athanasopoulos) - ARIMA, SARIMA, and exponential smoothing - free online at `https://otexts.com/fpp3/`
- Ames Housing Dataset documentation (De Cock, 2011) - Journal of Statistics Education
- FRED documentation for Iowa economic series: `https://fred.stlouisfed.org/tags/series?t=ames%3Bia`

---

## Credits and Acknowledgements

Ames Housing Dataset: De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).

Macroeconomic data: U.S. Census Bureau (retail trade, construction spending, new home sales series) and Federal Reserve Bank of St. Louis (FRED) - regional employment, wage, and housing series for Ames, Iowa.

R packages: tidyverse (Wickham et al.), glmnet (Friedman, Hastie, Tibshirani), randomForest (Breiman), forecast (Hyndman et al.), h2o (H2O.ai).
---

## Contact

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <sub>ehcastroh</sub>

  <a href="https://github.com/ehcastroh">GitHub</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>
