# Shopper Spectrum

Shopper Spectrum is a Streamlit app for exploring customer behavior and product relationships in historical retail transactions. It gives retail analysts a dashboard for the customer base, a tool for assigning a customer segment from purchase history, and an item-to-item product recommender.

## Problem statement

Transaction records capture what customers bought, when they bought it, and what they spent. Retail teams need that information summarized at the customer level to identify buying patterns and see which products tend to appeal to the same shoppers. Shopper Spectrum answers those questions with customer segments and purchase-based recommendations.

## Features

| Page | What you can do |
| --- | --- |
| Dashboard | View total customers, revenue, average customer spend, and product count. Explore the segment donut, RFM comparison table, and recency, frequency, and monetary histograms. |
| Customer Segmentation | Enter days since the last purchase, purchase count, and total spend, or fill the inputs from a customer profile preset. Select **Predict Customer Segment** to see the assigned cluster, its share of the customer base, and a radar comparison with the cluster average. The radar uses three scaled axes. Fewer recency days plot farther out. |
| Product Recommendations | Search by product name or stock code and request 1–10 results. Cards show the product name, SKU, model similarity when available, units sold, and unique buyers. You can also expand the results table or browse popular products. |

The sidebar provides navigation, a read-only color legend, and segment counts and shares. The images in [design/](design/) are mockups used as visual references.

## Tech stack

| Technology | Role |
| --- | --- |
| Python 3.13 | Recommended runtime for the pinned environment |
| Streamlit 1.58.0 | App layout, navigation, and widgets |
| pandas 3.0.3 and NumPy 2.4.6 | Transaction cleaning, aggregation, and data processing |
| scikit-learn 1.9.0 | Feature scaling, K-Means clustering, and cosine similarity |
| Plotly 6.8.0 | Interactive charts in the app |
| Matplotlib 3.10.9 and seaborn 0.13.2 | Analysis figures generated during preprocessing |

The full version list is in [requirements.txt](requirements.txt).

## Setup

Install Git and Python 3.13. Streamlit runs the Python source directly.

### 1. Get the project

Run these commands from the directory where you want the project folder. If you already have a checkout, run the remaining commands from its root.

```bash
git clone -b ui-redesign https://github.com/Vivshwan/Shopper_Spectrum.git
cd Shopper_Spectrum
```

### 2. Create a virtual environment and install dependencies

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 3. Check the data and model files

The checkout includes [online_retail.csv](online_retail.csv) and the trained segmentation package at `models/streamlit_model_package.pkl`. These files are sufficient to start the app. When `models/recommendation_model.pkl` is missing, the app builds an item-similarity matrix at startup for up to 500 products ranked by units sold.

To regenerate the model files and analysis figures, stop the app and run preprocessing from the project root. This overwrites the generated outputs in `models/`. The full item-similarity matrix takes more memory and disk space than the startup version. Restart the app afterward to load the regenerated artifacts.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m preprocessing
```

**macOS or Linux**

```bash
.venv/bin/python -m preprocessing
```

### 4. Run the app

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
.venv/bin/python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) and use the sidebar to switch between pages.

## Data and methodology

The included CSV is based on the UCI Online Retail dataset. It contains invoice numbers, stock codes, descriptions, quantities, invoice dates, unit prices, customer IDs, and countries. Preprocessing excludes canceled invoices, rows without customer IDs, and rows with nonpositive quantities or unit prices.

**Customer segmentation.** Each customer is represented by three RFM features. Recency is the number of days since their last purchase, measured from one day after the latest invoice in the cleaned data. Frequency is the number of distinct invoices. Monetary is the sum of quantity multiplied by unit price. The pipeline standardizes these features and fits four K-Means clusters labeled High-Value, Regular, Occasional, and At-Risk.

**Product recommendations.** A customer-by-product matrix stores the total quantity each customer purchased. Cosine similarity compares product columns based on these purchase patterns. The app ranks related items by that score and shows units sold and unique buyers from the cleaned transactions. If a matched product has no qualifying similarity results, the app can return popular products without a similarity score.

## Project structure

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit entry point, page layouts, model loading, and predictions |
| [preprocessing.py](preprocessing.py) | Data cleaning, feature engineering, model training, and figure generation |
| [online_retail.csv](online_retail.csv) | Historical transaction data used by the app and preprocessing |
| [models/](models/) | Segmentation artifacts, generated analysis figures, and the optional recommendation matrix |
| [.streamlit/config.toml](.streamlit/config.toml) | Streamlit theme settings |
| [Introduction_of_project.ipynb](Introduction_of_project.ipynb) | Project background and analysis summary |
| [design/](design/) | Reference mockups for the three pages |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot start the virtual environment | Recreate `.venv` with a local Python 3.13 installation. Virtual environments contain paths to their original interpreter. |
| The app reports a missing model or cannot find the CSV | Run Streamlit from the project root. Restore the checked-in files or regenerate the models with the preprocessing command above. |
| A product search shows popular suggestions | The product may be outside the startup similarity matrix or have no qualifying matches. Try another product or generate the full recommendation matrix. |
| The default port is busy | Append `--server.port 8502` to the run command and open [http://localhost:8502](http://localhost:8502). |

## Project credit

Vivshwan Krishna Tomar developed Shopper Spectrum as a machine learning capstone project. [Project notebook](Introduction_of_project.ipynb)
