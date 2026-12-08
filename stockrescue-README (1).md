# StockRescue

An AI agent for shop owners with a few branches. Every morning it tells them what to move between branches, what to order and what to discount. The owner approves or skips each one.

Built by a team of four for the NMKKN AI Hackathon 2026.

[Open the live app](https://stockrescue-hypersall.streamlit.app/) (the app is in Arabic)

## The problem

A shop owner with three to five branches often can't see what is sitting unsold and what is about to run out. So they order stock that another branch already has, while the extra stays on the shelf.

## How it works

1. **Forecast:** Chronos-Bolt predicts the next seven days of demand for every product in every branch.
2. **Sort:** each product is marked as selling well, slow or dormant, based on how many days its stock will last.
3. **Suggest:** the code works out which transfers, orders and discounts would help.
4. **Report:** an agent on Groq writes the morning report in Arabic. The code calculates every number and checks the report before it is shown. If the check fails, the app shows a template report instead.

## Results

| Test | Result |
|---|---|
| Forecast against a 28-day average, 2,400 tests | 13.8% lower error |
| Made-up numbers in 12 test reports | 0 |
| Missed sales over a simulated month, if every suggestion is approved | 97% lower |

We tested on synthetic data, so a real shop would be harder to predict.

## Data

73,100 rows of daily sales from 1 January 2022 to 1 January 2024: five branches with 20 products each, based on a synthetic retail dataset from Kaggle. The app simulates the last 30 days.

## Run it on your computer

```bash
git clone https://github.com/sara-mohamedQ/stockrescue.git
cd stockrescue
pip install -r requirements.txt
streamlit run app.py
```

To have the agent write the report, add your Groq key to `.streamlit/secrets.toml`. Without a key, the app uses the template report.

```toml
GROQ_API_KEY = "your-key"
```

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit screens |
| `agent.py` | Writes and checks the morning report |
| `forecast.py` | Reads the saved Chronos-Bolt forecasts |
| `inventory.py` | Works out how long stock will last and sorts the products |
| `suggestions.py` | Suggests transfers, orders and discounts |
| `simulate.py` | Saves approvals and recalculates stock day by day |
| `data.csv`, `forecasts.csv` | The sales data and the forecasts |

## Team

- Sara Mohamed
- Layan Al Mashhour
- Areej Alassiri
- Lina Alnaami

### Sara's part

I worked on the data and the forecasting with a teammate, then connected the app's screens to the rest of the project and put the final version together.
