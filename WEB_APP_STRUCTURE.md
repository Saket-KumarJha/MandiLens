# MandiLens web application structure

```text
Price_Behaviour_Regime_Discovery/
├── app.py                         # Flask server and API endpoints
├── model_service.py               # ML model loading and inference service
├── templates/
│   └── index.html                 # HTML pages and layout
├── static/
│   ├── css/
│   │   └── style.css              # Website styling and responsive layout
│   └── js/
│       └── script.js              # API calls, filters, charts, page navigation
├── models/
│   ├── regime_model.pkl           # Trained K-Means model
│   ├── scaler.pkl                 # Saved StandardScaler
│   └── model_metadata.json        # Feature names, clipping bounds and labels
├── data/processed/                # Feature-ready and labelled observations
├── outputs/reports/               # Evaluation and historical outcome reports
├── web_requirements.txt           # Flask web application dependencies
├── run_dashboard.bat              # Launches the new Flask website
└── run_streamlit_legacy.bat       # Optional previous Streamlit app
```

The browser never loads or runs the pickle model. It sends market filters to Flask using HTTP/JSON. The backend loads the model and scaler in `model_service.py`, prepares the latest feature vector from the project's existing feature-ready dataset, predicts the cluster and returns a JSON response.
