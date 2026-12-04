# Price Prediction Using R

A working R project that shows how macroeconomic indicators from the U.S. Census Bureau and Federal Reserve can extend the Ames Housing dataset beyond its standard micro-predictors (square footage, bathrooms, neighborhood) to predict monthly home sale prices. The project tests seven regression and machine learning methods alongside three time series baselines - Linear Trend, Random Walk, and ARIMA/SARIMA - making it a practical reference for comparing fundamentally different predictive strategies on the same target variable and drawing honest conclusions about when aggregate economic signals can and cannot substitute for house-level features.

---

## Learning Objectives

- Collect, clean, and merge external macroeconomic data with a structured tabular dataset
- Convert between monthly and quarterly time granularities in R using reusable helper functions
- Apply and compare regularized regression methods (Ridge, LASSO) against tree-based and deep learning baselines
- Fit and evaluate classical time series baselines (Linear Trend, Random Walk, ARIMA, SARIMA) on housing price data
- Interpret out-of-sample R-squared (OSR2) and understand why strong in-sample fit does not predict generalization
- Recognize when a cross-sectional dataset with aggregate predictors is better framed as a time series problem

---

## Data / File Dictionary

| File | Pipeline Role | Description |
|---|---|---|
| `clean_ames.R` | Step 1: Data Cleaning | Reads `qtr_ames.csv`, groups individual sale records by year and quarter using `dplyr`, computes mean `SalePrice` per quarter, writes `Ames Quarterly Responses.csv` |
| `var_per_to_qtr.R` | Step 1: Data Cleaning | Reads 60+ individual macro CSVs from the Census Bureau (monthly and quarterly cadence) and converts monthly series to quarterly averages using an inline `Month_to_Quarter()`; writes 12 grouped output files plus `Macroeconomic Indicators.csv` |
| `utils.R` | Shared Utilities | Defines the vectorized `Month_to_Quarter()` helper used across cleaning scripts; source this file before calling the function |
| `combine_macro_data.R` | Step 1: Data Cleaning | Converts Ames-specific FRED quarterly series (total wages, house price index, weekly wages) to monthly by repeating each quarterly value three times; also provides an alternative loop that detects periodicity automatically and merges all files in a directory |
| `stitch.R` | Step 1: Data Cleaning | Reads all `*.csv` files in the working directory using `bind_cols()` and writes a single merged monthly predictor table; run from a directory containing only the macro predictor CSVs |
| `EDA.Rmd` | Step 2: EDA | Exploratory scatter plots and correlation matrices comparing pairs of macroeconomic variables; rendered as an R Markdown report |
| `eda_house_prices.R` | Step 2: EDA | Exploratory data analysis on the merged dataset - produces scatter matrices, correlograms, density plots, and marginal distribution plots for five focal predictors (unemployment, goods production, average weekly earnings, labor force, patents) against log sale price |
| `time_dependence.R` | Step 3: Time Series | Plots all variables over time using stacked facet panels, fits a Linear Trend Model and a Random Walk baseline, and compares them side-by-side using `gridExtra`; reads `Monthly_Ames_and_Macro_Data.csv` |
| `ames_ml_analysis.R` | Step 3: ML Modeling | Full ML pipeline: reads `Ames_Macro_Monthly_Predictors.csv`, constructs a chronological train (2006-2008) / test (2009-2010) split, and fits Naive LM, Common Sense LM, Ridge, LASSO, Forward Stepwise, Random Forest, and a deep learning baseline via h2o; reports OSR2, MAE, and RMSE for each |
| `timeseries.Rmd` | Step 3: Time Series | Converts monthly Ames prices to quarterly, fits ARIMA and SARIMA models using the `forecast` package; rendered as an R Markdown report |
| `ts_predicting_house_prices.R` | Reference | Earlier exploratory ML analysis on letter-recognition data; kept as a reference for model evaluation patterns (logistic regression, CART, Random Forest, Boosting, ROC/AUC, confusion matrices) |

---

## Workflow Diagram

```
Raw Data Sources
(FRED, Census Bureau, Ames Housing Dataset)
         |
         v
[Step 1: Data Cleaning]
  clean_ames.R          <- converts Ames monthly sales to quarterly average prices
  var_per_to_qtr.R      <- unifies national macro series to quarterly cadence
  combine_macro_data.R  <- converts Ames FRED quarterly series to monthly
  stitch.R              <- merges all monthly CSVs into one predictor table
  utils.R               <- Month_to_Quarter() shared helper
         |
         v
[Step 2: Exploratory Data Analysis]
  EDA.Rmd               <- pairwise scatter plots of macro variable pairs
  eda_house_prices.R    <- merged dataset EDA with log price distributions
         |
         v
[Step 3: Modeling - two parallel tracks]
  ML track:
    ames_ml_analysis.R  <- Naive LM, Common Sense LM, Ridge, LASSO,
                           Forward Stepwise, Random Forest, Deep Learning
  Time series track:
    time_dependence.R   <- Linear Trend, Random Walk baselines
    timeseries.Rmd      <- ARIMA, SARIMA
```

---

## Step-by-Step Walkthrough

### Step 1: Data Cleaning

**Why this is the hardest step.** Macroeconomic data from FRED and the U.S. Census is collected at different frequencies - some series are monthly, others quarterly. Before any model can run, everything must land on the same time axis.

`var_per_to_qtr.R` handles the bulk of this: it reads 60+ individual CSV files (one per economic indicator) and passes monthly ones through `Month_to_Quarter()` to average each trio of months into a quarter. Quarterly series are read directly. The output is 12 grouped category files (e.g., `Quarterly Wholesale Trade.csv`, `Quarterly New Residential Construction.csv`) plus a final merged `Macroeconomic Indicators.csv`. Note that this script contains its own inline `Month_to_Quarter()` defined with explicit row indexing. The vectorized version in `utils.R` is the cleaner alternative and is used by scripts that source it.

`clean_ames.R` handles the Ames response side: it reads the raw Ames dataset, groups sale records by year and quarter using `dplyr`, and computes the mean `SalePrice` per quarter. This produces the quarterly response vector that the regression and time series models predict. Averaging across all homes sold in a quarter is intentional - the macro predictors describe economy-wide conditions, not individual properties, so the response must match that aggregate level.

`combine_macro_data.R` converts the Ames-specific FRED series (total wages, house price index, weekly wages at different establishment types) from quarterly to monthly by repeating each quarterly value three times. This is a deliberate simplification acknowledged in the script's comments: dividing would be more correct for stock-flow reasons, but the ratio of predictors to each other is preserved either way, so model results are unchanged. The script also provides an alternate loop that auto-detects cadence by row count and merges everything in one pass.

`stitch.R` is the final assembly step: it reads all `*.csv` files in the working directory with `bind_cols()` and writes `Ames Macro Monthly Predictors.csv`. Run it from a directory containing only the macro predictor CSVs.

`utils.R` defines `Month_to_Quarter()` once so it does not need to be copied into every script. The function groups rows sequentially in threes and returns the mean of each group. Source it at the top of any script that needs it: `source("utils.R")`.

### Step 2: Exploratory Data Analysis

`EDA.Rmd` visualizes pairwise relationships among the macro predictors using scatter and correlation matrix plots. The goal is to identify collinear predictors before fitting models, since both Ridge and LASSO handle multicollinearity differently - Ridge shrinks correlated predictors together, while LASSO tends to select one and zero out the others.

`eda_house_prices.R` examines the merged dataset. The script log-transforms the response before analysis. The reason: sale price in Ames spans a wide range, and untransformed prices make high-value outliers dominate squared-error metrics. Log price compresses that range and makes percentage errors comparable across the price distribution. Five focal predictors are examined with paired density and scatter-plus-marginal plots: unemployment rate, goods-producing employment, average weekly earnings, labor force size, and patents awarded in Story County.

### Step 3: Modeling

**Why two modeling tracks?** The macro predictors are measured at the population level - they describe economic conditions broadly, not the characteristics of individual houses. That means the project is actually predicting aggregate monthly price levels from aggregate economic signals - a time series problem as much as a cross-sectional one. Running both tracks makes the comparison honest.

**ML track (`ames_ml_analysis.R`):**

The training set covers January 2006 through December 2008 (36 months). The test set covers January 2009 through August 2010 (20 months). The split is chronological - not random - because random splits would allow the model to see future economic conditions during training, producing artificially optimistic results.

The response is log-transformed (`LogSalePrice`) before modeling. Model predictions can be back-transformed with `exp()` for dollar-scale interpretation.

- Naive Linear Regression: fits all predictors including polynomial expansions via `poly()`. Achieves high in-sample R-squared but overfits severely - a deliberate illustration of the curse of dimensionality.
- Common Sense LM: uses raw predictors without polynomial terms. More regularized by construction and a fairer baseline for Ridge and LASSO.
- Ridge (`alpha=0` in `glmnet`): penalizes the sum of squared coefficients toward zero but retains all predictors. `cv.glmnet` selects lambda by cross-validation. Ridge tends to perform best when many predictors carry signal.
- LASSO (`alpha=1`): penalizes the sum of absolute coefficients, setting some exactly to zero and effectively performing variable selection. `lambda.1se` is used rather than `lambda.min` to prefer sparser, more stable models.
- Forward Stepwise: starts from an intercept-only model and greedily adds predictors one at a time using `step()`, limited to 25 steps to prevent overfitting.
- Random Forest: ensemble of 500 decision trees. The `do.trace=FALSE` flag suppresses per-tree progress output. Variable importance is available via `varImpPlot()` if called on the fitted model.
- Deep Learning (h2o): two hidden layers of 10 neurons each, trained for 20 epochs. `h2o.init()` must be called before creating any `h2o` data frames. Java must be installed.

**Time series track (`time_dependence.R`, `timeseries.Rmd`):**

`time_dependence.R` fits two baselines against the monthly combined dataset. The Linear Trend Model regresses `SalePrice ~ TimePeriod` - a straight line through time. The Random Walk model uses yesterday's price as today's forecast, encoded as a lag-1 predictor column (`SalesYesterday`). Both models are plotted side-by-side with the raw time series using `gridExtra::grid.arrange()`, making it visually clear where each baseline breaks down. The training data runs from January 2006 through December 2008; the test data starts in 2010.

`timeseries.Rmd` converts monthly Ames prices to quarterly and uses `auto.arima()` from the `forecast` package to select ARIMA orders automatically, then fits a manual ARIMA(1,1,7) and SARIMA(1,1,7)(1,1,7)[12] for comparison.

### Results Summary

All macro-predictor models underperform the standard micro-predictor Ames baseline. The key finding: the 60+ macroeconomic series, while economically meaningful, do not carry enough Ames-specific signal to outperform house-level features (square footage, neighborhood, quality rating). Random Forest is the only ML model with positive test OSR2. Among time series models, ARIMA(1,1,7) produces the most visually plausible forecasts but is limited by the short training window (approximately 36 monthly observations).

---

## How to Run

```r
# 1. Set your working directory to the repo root
setwd("/path/to/Price_Prediction_Using_R")

# 2. Install dependencies (run once)
install.packages(c("tidyverse", "stringr", "glmnet", "pls", "leaps",
                   "randomForest", "caret", "h2o", "dplyr", "ggplot2",
                   "GGally", "plotly", "reshape2", "ggfortify", "lubridate",
                   "xts", "KFAS", "gridExtra", "forecast", "tseries",
                   "ggExtra", "corrgram", "readr"))

# 3. Data cleaning (run in order)
source("utils.R")           # load shared helpers first
source("clean_ames.R")      # produces: Ames Quarterly Responses.csv
source("var_per_to_qtr.R")  # produces: Macroeconomic Indicators.csv
                             # (requires all raw Census/FRED macro CSVs in working directory)

# Run combine_macro_data.R from a directory containing only the Ames FRED series:
source("combine_macro_data.R")  # produces: ConvertedQuarterData.csv

# Run stitch.R from a directory containing only monthly macro CSVs:
source("stitch.R")          # produces: Ames Macro Monthly Predictors.csv

# 4. EDA
# Knit EDA.Rmd from RStudio, or:
source("eda_house_prices.R")

# 5. Modeling
source("ames_ml_analysis.R")    # full ML pipeline (Ridge, LASSO, RF, h2o)
source("time_dependence.R")     # Linear Trend and Random Walk time series baselines
# Knit timeseries.Rmd for ARIMA/SARIMA
```

**Note on data availability.** The raw macroeconomic CSVs required by `var_per_to_qtr.R` and `combine_macro_data.R` are not included in this repository. National series (retail trade, construction, wholesale) were sourced from the U.S. Census Bureau. Ames-specific series (wages, employment, house price index) were downloaded from the Federal Reserve Economic Data portal at `https://fred.stlouisfed.org/tags/series?t=ames%3Bia%3Bquarterly&ob=f&od=asc`. The processed outputs (`Macroeconomic Indicators.csv`, `Ames Macro Monthly Predictors.csv`) are also not included because of file size. To reproduce from scratch, download the relevant FRED series for Story County, Iowa for the period 2006 through 2010.

---

## Key Concepts Glossary

**Out-of-sample R-squared (OSR2).** A measure of how well a model predicts on data it was not trained on. Defined as `1 - SSE/SST` where SST uses the training mean as the naive baseline. A negative value means the model does worse than simply predicting the average training price for every observation.

**Temporal data leakage.** The error of including future information in a model's training set. For time series data, train/test splits must respect chronological order. Shuffled splits are invalid because they allow the model to implicitly learn from future observations.

**Regularization (Ridge / LASSO).** A technique that adds a penalty term to the loss function to discourage large coefficients, reducing overfitting. Ridge penalizes the sum of squared coefficients; LASSO penalizes the sum of absolute values. LASSO can produce exact zeros and acts as a variable selector; Ridge does not.

**Lambda.** The strength of the penalty in Ridge or LASSO regression. Selected by cross-validation using `cv.glmnet`. The `lambda.1se` rule chooses the largest lambda within one standard error of the minimum cross-validation error, deliberately preferring sparser or more shrunken models over the technically optimal one.

**Log transformation.** Applying `log()` to the response before modeling. Used here because sale prices span a wide range; log scale compresses that range so that high-value homes do not dominate squared-error metrics. Predictions can be converted back to dollars with `exp()`.

**Macroeconomic indicator.** A statistical measure that reflects economic activity at a regional or national scale. Examples here include quarterly retail trade figures, construction spending, homeownership vacancy rates, and weekly wages for different classes of Ames-area employers.

**Quarterly average.** Each price observation in this project is the mean `SalePrice` across all Ames home sales in a given quarter or month, not a single transaction. This aggregation is necessary because the macro predictors describe economy-wide conditions, not individual properties.

**ARIMA(p, d, q).** Autoregressive Integrated Moving Average. `p` is the number of autoregressive lags, `d` is the degree of differencing applied to remove trends, and `q` is the number of moving average terms.

**SARIMA(p, d, q)(P, D, Q)[m].** Seasonal extension of ARIMA. Uppercase terms model seasonal patterns at period `m`. A seasonal differencing step (D) removes repeating annual patterns the non-seasonal component cannot capture.

**Random Walk.** A time series model where the next observation equals the current observation plus random noise, equivalent to using yesterday's value as today's forecast. Surprisingly competitive as a baseline for short financial series with strong autocorrelation.

**h2o.** An open-source distributed machine learning platform with an R API. Used here for the deep learning baseline. Requires Java and initialization via `h2o.init()` before any data frames can be created.

---

## Further Reading

- *Introduction to Statistical Learning with Applications in R*
- *Forecasting: Principles and Practice* - free online at `https://otexts.com/fpp3/`
- *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project* - Journal of Statistics Education, 2011
- FRED documentation for Iowa economic series: `https://fred.stlouisfed.org/tags/series?t=ames%3Bia`

---

## Credits and Acknowledgements

Ames Housing Dataset: De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).

Macroeconomic data: U.S. Census Bureau (retail trade, construction spending, wholesale trade, new home sales series) and Federal Reserve Bank of St. Louis (FRED) - regional employment, wage, and housing series for Ames, Iowa.

R packages: tidyverse (Wickham et al.), glmnet (Friedman, Hastie, Tibshirani), randomForest (Breiman), forecast (Hyndman et al.), h2o (H2O.ai), ggExtra (Attali), corrgram (Wright).

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via contact@ehcastroh.me

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">ehcastroh.me</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>

<sub>Last updated: 2026-12-03</sub>
