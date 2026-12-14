# 📊 InsightAI Pro
> An AI-powered Data Analytics Platform that transforms raw datasets into actionable business insights using Machine Learning and Google Gemini.
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
---
## Project Overview
**InsightAI Pro** is a full-featured analytics platform designed for business analysts, students, researchers, data scientists, startups, managers, and consultants. It bridges the gap between raw data and decision-ready insights by combining automated exploratory data analysis, interactive visualizations, machine learning modeling, and Google Gemini-powered natural language explanations in a single, polished interface.
---
## Architecture
The application follows a **modular, layered architecture**:
- **Presentation Layer** — Streamlit multipage app (`app.py` + `pages/`)
- **Business Logic Layer** — Utility modules (`utils/`)
- **Data Layer** — Sample datasets and generated reports
- **Asset Layer** — Styles, logos, and static resources
Business logic is fully separated from UI. Every utility module exposes a clean public API consumed by page modules.
---
## Features
- **Smart Dashboard** — Upload CSV/Excel, instant profiling, data quality score
- **Automatic EDA** — Summary stats, column profiling, skewness, kurtosis, outliers
- **Interactive Visualizations** — Auto-detected Plotly charts, 15+ chart types
- **Data Cleaning** — Duplicates, missing values, encoding, normalization
- **Google Gemini AI Insights** — Executive summary, risk/opportunity analysis, recommendations
- **Chat With Data** — Conversational Q&A with session history
- **Machine Learning** — Auto problem detection, 7 models, full evaluation suite
- **AI Recommendation Engine** — Post-training business implications
- **PDF Report Generator** — Professional branded reports
- **Settings** — API key management, theme, session reset
---
## Screenshots

### Landing Page
![Landing page](screenshots/landing.png)

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Visualizations
![Visualizations](screenshots/visualizations.png)

### AI Insights
![AI insights](screenshots/ai_insights.png)

### Chat With Data
![Chat with data](screenshots/chat.png)

### Machine Learning
![Machine learning](screenshots/ml.png)
---
## Folder Structure
```
InsightAI-Pro/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .env.example
├── pages/
│   ├── Dashboard.py
│   ├── AI_Insights.py
│   ├── Chat_With_Data.py
│   ├── Machine_Learning.py
│   ├── Data_Cleaning.py
│   ├── Visualizations.py
│   ├── Report_Generator.py
│   └── Settings.py
├── utils/
│   ├── ai.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── ml.py
│   ├── report.py
│   ├── helpers.py
│   ├── prompts.py
│   ├── session.py
│   └── config.py
├── assets/
│   ├── logo.png
│   ├── favicon.png
│   └── styles.css
├── sample_data/
│   ├── sales.csv
│   ├── marketing.csv
│   └── employee_attrition.csv
├── reports/
├── screenshots/
└── tests/
    ├── test_ai.py
    ├── test_ml.py
    └── test_loader.py
```
---
## Installation
```bash
# Clone the repository
git clone https://github.com/garimasingh1592005-ctrl/InsightAI-Pro.git
cd InsightAI-Pro
# Create a virtual environment (Python 3.12)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
# Install dependencies
pip install -r requirements.txt
```
---
## Configuration
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/).
The API key can also be set from the **Settings** page inside the app.
---
## Deployment
### Streamlit Community Cloud
1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Select the repository and set the main file path to `app.py`.
4. Add `GEMINI_API_KEY` as a secret (or set it inside the app).
5. Click **Deploy**.
No additional modifications are required.
### Local Deployment
```bash
streamlit run app.py
```
---
## Usage
1. Open the app in your browser.
2. Navigate to **Dashboard** and upload a CSV or Excel file.
3. Go to **Data Cleaning** to preprocess the dataset.
4. Explore **Visualizations** for interactive charts.
5. Visit **AI Insights** for Gemini-powered analysis.
6. Use **Chat With Data** to ask natural-language questions.
7. Train models in **Machine Learning**.
8. Generate a PDF report in **Report Generator**.
---
## Tech Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| UI Framework | Streamlit |
| Data Processing | Pandas, NumPy, SciPy |
| Visualization | Plotly, Matplotlib |
| Machine Learning | Scikit-Learn |
| AI | Google Gemini API |
| Reporting | ReportLab, OpenPyXL |
| Configuration | python-dotenv |
---
## Future Improvements
- Multi-dataset comparison view
- Time series forecasting with Prophet / ARIMA
- Natural language chart generation
- Collaborative session sharing
- Custom model upload support
- Scheduled report generation
---
## Contributing
1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/new-feature`.
3. Commit changes: `git commit -m 'Add new feature'`.
4. Push: `git push origin feature/new-feature`.
5. Open a pull request.
Please ensure all tests pass: `pytest tests/`.
---
## License
This project is licensed under the MIT License. See [LICENSE](LICENSE).
