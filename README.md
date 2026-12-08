# Customer Churn Prediction

This app estimates how likely a phone or internet customer is to leave. Enter how long they have been a customer, what kind of contract they have, and how much they pay each month. The app shows their estimated chance of leaving and labels them “Likely to leave” or “Likely to stay.”

[Open the live app](https://agimama-customer-churn.streamlit.app/)

## Where the data came from

The data covers 7,043 customers and has 21 columns. I found 11 blanks where the file records how much each customer paid over time. I kept those customers because the model only needs the three details shown in the app. [Get BlastChar’s data on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Run it on your computer

Install Python 3.12, then open a terminal in the main project folder. On macOS or Linux, run these commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, run the same commands in PowerShell. Use `.\.venv\Scripts\Activate.ps1` in place of the second line.

### Open the app

Run `python -m streamlit run streamlit_app.py`. The app uses the saved model in `churn.joblib`, so you can open it right away.

### Run the notebook and rebuild the model

Download and unzip the Kaggle file. Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in a folder named `data` inside the main project folder. Open the notebook with `python -m notebook telco_churn.ipynb`, then run all the cells. You can also run the notebook and save its results with this command.

```bash
python -m nbconvert --to notebook --execute --inplace telco_churn.ipynb
```

## How I tested the models

I used one group of customers to train the models and a second group to choose the model and its cutoff. The cutoff is the chance of leaving at which the app starts flagging customers. I checked the results on a separate test group of 1,409 customers.

**Recall** is the share of customers who left that the model flagged. **Accuracy** is the share of all predictions that were right. **Precision** is the share of flagged customers who actually left.

| Model | Cutoff | Recall | Accuracy | Precision |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 23.0% | 85.56% | 70.19% | 46.65% |
| Random Forest (first version) | 20.0% | 84.22% | 68.91% | 45.39% |
| **Random Forest (live app)** | **23.2%** | **83.16%** | **71.97%** | **48.37%** |

I picked Random Forest because it caught more customers who left in the group I used to choose the model. Logistic Regression scored higher on the separate test group.

A false alarm is when the app flags a customer who stays. I raised the cutoff to 23.2% to reduce false alarms and still catch at least 83% of customers who left. On the test group, false alarms fell from 379 to 332. The app caught 311 of the 374 customers who left, four fewer than before.
