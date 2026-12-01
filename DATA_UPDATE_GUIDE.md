# MandiLens data update guide

## Official source
MandiLens can append Potato mandi observations from the Government of India's data.gov.in resource:
- Dataset: https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi
- Resource API: https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070
- Publisher: Directorate of Marketing and Inspection, Ministry of Agriculture and Farmers Welfare.

The resource provides daily market observations (state, district, market, commodity, variety, grade, arrival date, minimum, maximum and modal prices). It is a daily reporting source, not a guaranteed real-time feed. A mandi may report late or not report on a particular date.

## One-time setup
1. Register/sign in at https://data.gov.in/ and obtain your own API key.
2. Copy `.env.example` to `.env` in the project root.
3. Put your key after `DATA_GOV_IN_API_KEY=`. Never commit `.env` or share your key.
4. Install dependencies: `python -m pip install -r web_requirements.txt`.

## Update the dataset
From the project root run:

```bash
python sync_mandi_data.py
```

The script downloads Potato records, restricts them to the three states already represented in this project, normalises the columns, removes exact duplicate records, and appends new observations. Before changing the raw CSV, it creates a timestamped backup in `data/raw/`.

Then regenerate the model and evaluation artifacts:

```bash
python train.py
```

Restart the Flask app:

```bash
python app.py
```

## Important safeguards
- The update script does not invent prices or fill missing mandi reports.
- The latest reported date is not necessarily today's date.
- The dashboard must show the actual latest observation date and warn when data is older than 14 days.
- The API key is required; this project does not include or embed a shared key.
- Retraining updates the clustering artifacts. Compare silhouette, cluster balance, regime price separation and year-wise reports before treating the refreshed model as improved.
- Historical selling outcomes are gross modal-price comparisons, not net profit. Storage, transport, labour and quality-loss costs are not included.
