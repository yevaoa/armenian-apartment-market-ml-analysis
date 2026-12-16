# Armenian Apartment Market Analysis and Machine Learning

## Project Overview

This project analyzes apartment advertisements in Armenia using data collection, statistical analysis, and machine learning. It focuses on two market segments: apartments for sale and apartments for rent.

The project collects listing information from **[kvartal.am](https://kvartal.am/)** and uses the resulting datasets to explore property characteristics and advertised prices. The complete workflow is implemented in one Jupyter Notebook, from web scraping and data preparation to model evaluation and conclusions.

> **Note:** The prices are advertised asking prices, not confirmed transaction prices.

## Project Objectives

The project has three main machine-learning objectives, supported by exploratory data analysis.

### 1. Regression — Apartment Price Prediction

Regression models estimate an apartment's advertised price using available characteristics such as area, number of rooms, floor, district, and construction type.

Sale and rental listings are modeled separately because they represent different markets and price distributions.

### 2. Classification — Apartment Price Categories

Classification models assign apartments to one of three relative price categories:

- Affordable
- Medium-priced
- Expensive

The categories are based on price per square metre. Their boundaries are calculated from the training data separately for sale and rental listings. They represent relative price levels within each dataset, not fixed market-wide price limits.

### 3. Clustering — Groups of Similar Apartments

Clustering identifies groups of apartments with similar characteristics without using predefined labels. The resulting groups are examined to identify patterns such as differences in apartment size, location, and construction type.

### Exploratory Data Analysis

Before training the models, the project examines the datasets through descriptive statistics and visualizations. Questions include:

- Which Yerevan districts have the highest median asking price per square metre?
- How are apartment area and asking price related?
- How do asking prices differ by construction type?
- Which districts have the largest number of advertisements?
- Do listings marked as new buildings have different asking-price levels?
- Which available characteristics are most useful for predicting prices?

Renovation and apartment condition are not analyzed because the current listing-card scrapers do not collect these fields reliably.

## Data Collection

The notebook scrapes apartment listing cards from the following sections of kvartal.am:

| Market segment | Source |
|---|---|
| Apartments for sale | [kvartal.am — Sale](https://kvartal.am/vacharq/bnakaranner/) |
| Apartments for rent | [kvartal.am — Rent](https://kvartal.am/vardzakalutyun/bnakaranner/) |

The scraper uses Python `requests` to retrieve pages and `BeautifulSoup` to parse their HTML. It follows pagination and saves the collected records as CSV files.

### Collected Information

Depending on what is available on each listing card, the scraper extracts:

- Listing ID, title, URL, and image URL
- Advertised price and displayed price-per-square-metre text
- District or locality and address
- Apartment area, room count, and floor information parsed from the title
- Construction type
- New-building and owner indicators, when available
- Scraping timestamp and source page number

The current scraper does not open every apartment's detail page. Therefore, full descriptions, renovation status, and other information that appears only on detail pages are not collected.

### Output Datasets

| Dataset | File name |
|---|---|
| Sale listings | `kvartal_apartments.csv` |
| Rental listings | `kvartal_rent_apartments.csv` |

These files are generated when the scraping cells are executed. They are not automatically included in the repository or embedded in the notebook.

### Scraping Configuration

The full-scrape-enabled notebook uses the following settings:

| Setting | Value | Description |
|---|---:|---|
| `RUN_SCRAPE_SMOKE_TEST` | `True` | Tests the first page of each market section |
| `RUN_FULL_SCRAPE` | `True` | Collects or resumes the available listing pages |
| `SCRAPE_MAX_PAGES` | `None` | Uses the page count detected from pagination |
| `REQUEST_DELAY_SECONDS` | `1.0` | Delay between page requests |
| `MAX_REQUEST_RETRIES` | `4` | Number of retries for temporary request errors |
| `SAVE_EVERY_PAGES` | `25` | Saves progress after every 25 newly attempted pages |

Run the smoke tests and inspect their output before starting a full scrape. A full scrape makes many requests and may take a considerable amount of time. The scraper periodically saves CSV checkpoints and can use saved page numbers to resume after an interruption. Keep the CSV files in the notebook's working directory when resuming.

To use previously collected CSV files without starting a full scrape, set `RUN_FULL_SCRAPE = False` in the configuration cell.

## Data Cleaning and Preprocessing

The notebook prepares the sale and rental datasets separately. The main steps include:

1. Normalize text and extract numeric price and currency information.
2. Remove duplicate advertisements using listing URLs.
3. Parse area, room count, floor, and total floors.
4. Convert prices to USD only when the listing is already priced in USD or a documented conversion rate is configured.
5. Calculate price per square metre from the cleaned price and apartment area.
6. Compare calculated unit prices with the price-per-square-metre text shown by the source, when available.
7. Review missing values, currencies, duplicate links, invalid prices, and implausible area values.

### Currency Handling

The default conversion settings (`AMD_PER_USD`, `EUR_TO_USD`, and `RUB_TO_USD`) are `None`. As a result, only listings explicitly priced in USD are included in the machine-learning experiments unless documented conversion rates are configured. Listings in other currencies can remain in descriptive summaries, but they are not silently converted.

For the current model preparation, an apartment must have a positive USD asking price and an area between 10 m² and 600 m². At least 50 model-ready records are required in a market segment before its supervised-learning experiments can run.

## Exploratory Data Analysis

The notebook creates statistical summaries and visualizations covering:

- Asking-price and price-per-square-metre distributions
- Apartment area compared with asking price
- Median asking price per square metre by recognized Yerevan district
- Number of advertisements by district
- Asking-price differences by construction type
- Asking-price differences between new-building and other listings
- Missing values, currencies, duplicates, and potential outliers

The district analysis uses a predefined list of Yerevan districts. Listings with labels outside this list are not included in Yerevan-only district comparisons.

## Machine Learning Methods

Sale and rental listings are modeled independently. The notebook uses an 80/20 train-test split and a fixed random state of `42` to support reproducibility.

### Regression Models

**Target:** `price_usd`, the advertised total price in USD.

The notebook compares:

- Dummy Regressor
- Ridge Regression
- Random Forest Regressor
- Extra Trees Regressor

The target is log-transformed during model fitting and converted back to the original price scale for predictions. Models are evaluated using:

- **MAE:** Mean Absolute Error; lower values indicate smaller average prediction errors.
- **RMSE:** Root Mean Squared Error; lower values indicate smaller errors, with larger errors receiving more weight.
- **R²:** Coefficient of determination; higher values generally indicate a better fit.

The best regression model for each market segment is selected using test-set MAE.

### Classification Models

**Target:** One of three relative price categories based on USD asking price per square metre: Affordable, Medium-priced, or Expensive.

The notebook compares:

- Dummy Classifier
- Logistic Regression
- Random Forest Classifier

The category thresholds are calculated using the training subset only, then applied to both training and test data. Models are evaluated using accuracy, balanced accuracy, and macro F1-score. The best classifier for each market segment is selected using test-set macro F1-score. Classification reports and confusion matrices are also generated.

### Clustering

The notebook uses **MiniBatch K-Means** to identify groups of similar apartments. It evaluates cluster counts from `k = 2` to `k = 6` and selects the best valid result using the silhouette score.

Price is excluded from the clustering features so that groups are based on apartment characteristics rather than price itself. Features may include area, rooms, floor, district, construction type, and new-building information. Cluster profiles summarize the groups using available property and price statistics.

## Model Preprocessing and Evaluation

Numeric features are imputed using the median and standardized. Categorical features are imputed using the most frequent value and encoded using one-hot encoding. These transformations are included in the model pipelines and are fitted on the training data to avoid using information from the test set during preprocessing.

The notebook reports evaluation metrics and model comparisons separately for sale and rental listings. Actual results are generated only after the real CSV datasets have been collected or loaded and the relevant cells have been executed. Test-data checks are not market findings.

## Results and Interpretation

This section separates results that are already visible in the supplied scraper output from results that still require the full project notebook to be run. It does not treat test data, illustrative examples, or expected outputs as actual Armenian market findings.

### 1. Recorded sale-scraping result

A previous execution of the supplied sale-scraper notebook recorded the following result:

| Result | Recorded value | Meaning |
|---|---:|---|
| Sale listings saved | **30,864 unique listings** | The scraper saved 30,864 distinct listing records, deduplicated by listing link, to `kvartal_apartments.csv`. |
| Pages reported by the website | **1,544 pages** | This was the pagination count detected during that earlier scrape; it is not a guarantee that the website currently has the same number of pages. |
| Listings on the first test page | **20 listings** | The first-page test successfully parsed 20 listing cards. |
| Temporary HTTP errors | **3 initial HTTP 502 errors** | Three page requests initially failed. The scraper retried failed pages; the final saved output did not report any pages still failing. |

These are historical results from the earlier sale-scraper execution, not a fresh crawl performed by the current combined ML notebook. They describe advertisements available at that collection time, not completed apartment transactions or the entire Armenian housing market.

### 2. Rental-data and machine-learning status

| Project output | Status | What can currently be concluded |
|---|---|---|
| Sale dataset | A previous scraper run saved 30,864 unique records | A sale-listing collection was completed and saved at that time. The CSV itself must be present in the notebook's working directory to reproduce the analysis. |
| Rental dataset | No executed rental-scraper result was supplied | The number and quality of collected rental listings have not yet been verified. |
| Exploratory Data Analysis | Pending execution on the project datasets | No district ranking, median price, or statistical relationship should be reported as a final finding yet. |
| Regression | Pending execution on real sale and rental CSV files | No verified price-prediction error or best regression model is available yet. |
| Classification | Pending execution on real sale and rental CSV files | No verified classification score or best classifier is available yet. |
| Clustering | Pending execution on real sale and rental CSV files | No verified cluster count, silhouette score, or apartment-group profile is available yet. |

The current combined project notebook has not been executed against the real sale and rental CSV files in the supplied workspace. Therefore, numerical EDA findings and machine-learning scores are intentionally not filled in here. Run the notebook on the collected datasets before presenting those values as project results.

### 3. How to interpret the EDA results

| Analysis output | What it means |
|---|---|
| Median asking price per m² by district | Shows the typical asking price per square metre among the listings in each district. A higher median means listings are advertised at a higher unit price in that sample. It does not prove that every apartment in that district is more expensive. |
| Number of listings by district | Shows how many advertisements were collected for each district. A larger count means more listings appeared in the collected dataset; it is not necessarily the total number of apartments available in the district. |
| Apartment area vs. asking price | Shows whether larger apartments tend to have higher total asking prices. A visible relationship is an association, not proof that area alone causes the price difference. |
| Asking price by construction type | Compares the prices of listings with different recorded building types. Differences may also reflect location, area, age, and other characteristics. |
| New-building comparison | Compares asking prices for listings marked as new buildings with other listings. The result depends on how consistently the source labels this field. |
| Price and price-per-m² distributions | Show the range, concentration, skew, and possible extreme values in the advertised prices. A small number of very expensive listings can pull the mean upward, which is why the median is also useful. |

### 4. How to interpret regression results

Regression predicts the numerical advertised price in USD. The notebook compares models using a held-out test set that is not used to fit the model.

| Metric | Meaning | Better result |
|---|---|---|
| **MAE** (Mean Absolute Error) | The average absolute difference between predicted and advertised prices, in USD. For example, an MAE of `$8,000` would mean that predictions are off by about $8,000 on average in absolute terms. This is an explanation of the metric, not a measured project score. | Lower |
| **RMSE** (Root Mean Squared Error) | Prediction error in USD that penalizes large mistakes more strongly than MAE. If RMSE is much higher than MAE, some predictions may have relatively large errors. | Lower |
| **R²** (Coefficient of Determination) | Indicates how much variation in test-set prices is explained by the model relative to a simple mean-price baseline. A value near 1 is strong, 0 is similar to the baseline, and a negative value is worse than that baseline. | Higher |

The notebook selects the best regression model for each market segment using the lowest test-set MAE. Sale and rental models should be assessed separately because their price scales and market behavior differ.

### 5. How to interpret classification results

Classification predicts whether a listing belongs to the Affordable, Medium-priced, or Expensive group. The groups are based on price per square metre and training-data quantiles. They are relative categories within the relevant sale or rental dataset, not official Armenian market price bands.

| Metric | Meaning | Better result |
|---|---|---|
| **Accuracy** | The proportion of all test listings assigned to the correct category. It can look high when one category is more common than the others. | Higher |
| **Balanced accuracy** | The average recall across the three categories. It gives each category equal weight, making it useful when category sizes differ. | Higher |
| **Macro F1-score** | Calculates the F1-score for each category and averages them equally. It balances precision and recall without allowing the largest category to dominate the score. | Higher |
| **Confusion matrix** | Compares actual categories with predicted categories. Correct predictions appear on the main diagonal; off-diagonal values show which categories are being confused. | More values on the diagonal |

The notebook chooses the best classifier for each market segment using the highest test-set macro F1-score.

### 6. How to interpret clustering results

Clustering groups listings with similar property characteristics. The algorithm does not receive apartment price as an input feature; prices are added later to help describe the resulting groups.

| Output | Meaning |
|---|---|
| **Selected k** | The number of clusters chosen from the tested values (`k = 2` through `k = 6`). It is the best-scoring tested option, not necessarily the only meaningful way to divide the market. |
| **Silhouette score** | Measures how well-separated the clusters are. Values closer to 1 indicate clearer separation, values near 0 indicate overlapping groups, and negative values may indicate poorly assigned listings. |
| **Cluster profile** | Summarizes each group using its listing count, median area, median number of rooms, median asking price, median price per m², and most common district and building type. |

Cluster descriptions should be based on the actual profiles. For example, a cluster should only be called “large apartments” or “central apartments” if its median area or most common district supports that description.

### 7. Final-results table to complete after execution

After the rental scrape and full notebook run, fill this table using the generated output. Do not enter estimates or illustrative numbers.

| Experiment | Sale results | Rental results |
|---|---|---|
| Model-ready listings | To be measured | To be measured |
| Best regression model | To be measured; report MAE, RMSE, and R² | To be measured; report MAE, RMSE, and R² |
| Best classification model | To be measured; report macro F1 and balanced accuracy | To be measured; report macro F1 and balanced accuracy |
| Clustering | To be measured; report selected k and silhouette score | To be measured; report selected k and silhouette score |
| Main EDA findings | To be summarized from actual charts and statistics | To be summarized from actual charts and statistics |

All reported results describe the collected advertisements. They should not be interpreted as causal effects, official transaction statistics, or a complete census of the Armenian apartment market.

## Technologies Used

- Python
- Jupyter Notebook
- Requests
- Beautiful Soup
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

The notebook installs its main dependencies in its first code cell. No separate project-specific Python files or custom Python modules are required.

## How to Run the Project

1. Download or clone the project repository.
2. Open `armenian_apartment_market_ml_project_full_scrape_enabled.ipynb` in Jupyter Notebook, JupyterLab, or a compatible notebook environment.
3. Make sure the environment has internet access and that the notebook's working directory is writable.
4. Run the notebook cells in order, starting from the first cell.
5. Review the sale and rental scraping smoke-test output.
6. With `RUN_FULL_SCRAPE = True`, allow the scraper to collect or resume the listing pages. The two CSV datasets will be created in the working directory.
7. Continue through the dataset overview, cleaning, EDA, and machine-learning sections.
8. Review the generated charts, statistical summaries, model metrics, comparisons, and conclusions.

To analyze existing datasets without collecting listings again, set `RUN_FULL_SCRAPE = False` and make sure both CSV files are present in the notebook's working directory. If a required CSV file is missing, the data-dependent analysis and experiments cannot be completed for that market segment.


## Project Workflow

The notebook is organized into the following stages:

1. Introduction and project objectives
2. Data collection and web scraping
3. Dataset overview
4. Data cleaning
5. Data preprocessing
6. Exploratory Data Analysis
7. Analytical findings
8. Problem definition
9. Dataset preparation
10. Regression experiments
11. Classification experiments
12. Clustering experiments
13. Model evaluation
14. Model comparison
15. Best model selection
16. Model interpretation
17. Conclusions

## Limitations

- Advertised asking prices may differ from final sale or rental prices.
- Renovation and apartment condition are not collected reliably by the current listing-card scraper.
- Rental billing periods should be checked against the website's conventions before interpreting all rental prices as monthly.
- Non-USD listings are excluded from the machine-learning experiments by default unless documented currency conversion rates are configured.
- District analysis depends on the district labels recognized by the notebook.
- Website layout changes, incomplete advertisements, stale listings, and parsing errors may affect data quality.
- The scraped data represents a snapshot of listings at collection time. Market changes require repeated data collection over time.
- Correlations and feature importance show associations in the collected data; they do not prove that a feature causes a price change.

## Final Note

This project is an educational analysis of online apartment advertisements. The quality of its findings depends on the completeness and accuracy of the collected data. Run the full workflow on the real sale and rental datasets before reporting listing counts, statistical findings, or model performance as results about the Armenian apartment market.
