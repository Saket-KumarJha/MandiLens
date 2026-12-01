# MandiLens — Price Behaviour Regime Discovery

**Smart India Hackathon 2026 | SIH26132 | Government of Maharashtra**

## Main web application (HTML + CSS + JavaScript)

The primary dashboard is now a custom website. HTML, CSS and JavaScript are kept separate from the Python Flask backend and the saved machine-learning model.

### Start on Windows
1. Open this project folder in VS Code.
2. Open the terminal in this folder.
3. Run `python -m pip install -r web_requirements.txt`.
4. Run `python app.py`.
5. Open `http://127.0.0.1:5000`.

Or double-click `run_dashboard.bat`. The previous Streamlit dashboard is retained as an optional legacy version; launch it with `run_streamlit_legacy.bat`.


**Smart India Hackathon 2026 | SIH26132 | Government of Maharashtra**

## Project objective
Discover unsupervised price-behaviour regimes for Potato in Uttar Pradesh, Tamilnadu and Haryana so users can compare the latest available mandi observation with historical behaviour. This is not a price forecasting system and does not guarantee a sell/hold outcome.

## Dataset
The project uses the supplied student-sourced public mandi dataset. Original columns: state, district, market, commodity, variety, grade, min/max/modal price and price date. The pipeline selects Potato and the three states with the highest Potato observation counts in the supplied file. Date parsing is explicit `MM/DD/YYYY`. Source data is preserved in `data/raw/`.

## Project architecture
- `notebooks/Price_Behaviour_Regime_Discovery.ipynb`: documented workflow.
- `src/data_preprocessing.py`: validation, state selection and daily series preparation.
- `src/feature_engineering.py`: within-series lagged price behaviour features.
- `src/regime_discovery.py`: K-Means selection and regime interpretation.
- `src/evaluation.py`: separation, yearly stability and monthly baseline summaries.
- `src/selling_analysis.py`: future observed price matching at 7/15/30/60 days.
- `train.py`: end-to-end training and report generation.
- `dashboard/app.py`: Streamlit farmer-facing explorer.
- `models/`: saved model, scaler and metadata.
- `outputs/`: reports and figures.

## Installation
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
1. Put the source CSV at `data/raw/Agriculture_price_dataset.csv`.
2. Train and generate artifacts:
   ```bash
   python train.py
   ```
3. Launch dashboard:
   ```bash
   streamlit run dashboard/app.py
   ```
4. Open the notebook in Jupyter:
   ```bash
   jupyter notebook notebooks/Price_Behaviour_Regime_Discovery.ipynb
   ```

## Methodology
Rows are selected for Potato in the top three states by record count in the supplied dataset. Price dates are parsed as month/day/year. Dated records with missing dates or non-positive modal prices are excluded from the modelling series; zero minimum/maximum prices and price-order anomalies are audited and retained in the source audit. Same-day duplicate reports for the same state/district/market/variety/grade are aggregated using medians.

Feature engineering is performed independently per market/variety/grade series using only current and prior observations. Features describe deviations from prior 7- and 30-observation means, returns, momentum, rolling volatility and within-day spread. Training uses a chronological 80/20 split. Candidate K values 2–5 are compared by sampled silhouette score; the chosen K is data-driven and is not forced to 3. The scaler and K-Means model are persisted.

## Evaluation and interpretation
The pipeline reports silhouette on the chronological holdout, realised-price separation, year-wise regime characteristics, a monthly average price baseline, and observed future-price outcomes at configurable horizons. Irregular reporting is handled by matching the first observation on/after the target date within a 3-calendar-day tolerance. Outcomes are gross price comparisons, not net profit; storage costs, quality loss and transport are not available in the dataset.

## Important limitations
- Dataset is student-sourced public data and may not represent all mandis or all dates.
- The newest date in the supplied file may be stale relative to today's date; the dashboard warns about data age.
- Modal prices are market-level observations, not individual farmer sale prices.
- Regime labels are descriptive; clustering is not a forecast.
- Historical waiting outcomes are observational and may be affected by seasonality, market conditions, quality, and selection effects.
- No storage-cost, transport-cost, quality-loss, or farmer harvest-date fields are present. Do not interpret gross outcomes as guaranteed profit or direct sell/hold advice.


## Dashboard pages
The Streamlit app is organised into six presentation-ready pages:
1. **Project overview** – project story, coverage and key dataset metrics.
2. **Current mandi regime** – mandi filters, latest observed modal price, data-age warning and recent trend.
3. **Historical regime explorer** – regime separation, frequencies, market history and year-wise characteristics.
4. **Sell now vs. wait** – historical gross price outcomes at supported waiting horizons.
5. **Model evaluation** – candidate K comparison, silhouette, realised-price separation, yearly stability and monthly baseline.
6. **Data & methodology** – dataset audit, engineered features, assumptions and limitations.

On Windows, double-click `run_dashboard.bat` to create a virtual environment, install dependencies and launch the dashboard. Alternatively, follow the installation and run commands above.


## New HTML/CSS/JavaScript web dashboard

The project now includes a separate web application built with HTML, CSS, JavaScript, Flask and the existing saved ML model.

### Run the new website (Windows)
```bash
python -m pip install -r web_requirements.txt
python app.py
```
Open `http://127.0.0.1:5000` in your browser. You can also double-click `run_web_dashboard.bat`.

### Separation of responsibilities
- `templates/index.html`: frontend page structure.
- `static/css/style.css`: frontend styling.
- `static/js/script.js`: browser interactions and charts.
- `app.py`: Flask routes and JSON API.
- `model_service.py`: loads the saved K-Means model/scaler and performs inference.
- `models/`: model artefacts remain separate from the frontend.

## SIH requirement updates

The project includes reports for chronological holdout silhouette, realised-price separation, year-wise regime characteristics, cluster balance, historical waiting outcomes and a previous-completed-month average baseline. The year-wise table reports regime share and median-price change by year as descriptive stability diagnostics; it is not a formal proof of invariant clusters.

### Refreshing Potato mandi data
See [DATA_UPDATE_GUIDE.md](DATA_UPDATE_GUIDE.md). The optional updater uses the official data.gov.in daily mandi-price resource. It requires your own API key in a local `.env` file. The source is daily market reporting, not guaranteed intraday/live data. After syncing, run `python train.py` to rebuild the processed data, model and reports.

### Run the website
Double-click `start_mandilens.bat` from the project root to start Flask and open the dashboard after the server is ready. Alternatively run `python app.py` and visit `http://127.0.0.1:5000`.

## Clustering algorithm comparison

The training pipeline benchmarks K-Means, DBSCAN and Agglomerative Clustering using Silhouette, Davies–Bouldin Index, cluster balance and DBSCAN noise coverage. K-Means inertia is plotted as an elbow diagnostic; the limitations are documented in `outputs/reports/ALGORITHM_EVALUATION_README.md`. K-Means remains the current operational model until candidate algorithms have an appropriate out-of-sample assignment strategy and temporal validation.


## Algorithm comparison dashboard

Open **Model evaluation** to review the clustering methods separately:
- K-Means: best tested K, Silhouette, Davies–Bouldin, cluster count, and all tested K values.
- DBSCAN: best tested `eps` / `min_samples`, Silhouette and Davies–Bouldin on non-noise observations, noise percentage, and parameter-search table.
- Agglomerative: best tested linkage / cluster count, Silhouette, Davies–Bouldin, and all tested configurations.
- Side-by-side charts compare the best tested Silhouette and Davies–Bouldin values.
- The Elbow explanation lists its limitations and clarifies that it applies to K-Means inertia only.

The best internal metric configuration is exploratory, not automatically the deployed model. Temporal stability, cluster balance, realised-price separation, DBSCAN noise coverage, and farmer relevance must also be considered.
