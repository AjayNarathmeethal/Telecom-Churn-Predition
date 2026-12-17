# Telecom Customer Churn Prediction

An interactive Streamlit application for exploring telecom customer churn and predicting the likelihood that an individual customer will leave the service. The application is based on the data preparation and logistic-regression workflow in the original Jupyter notebook.

## Application preview

Add screenshots of the running application in this section after launching it locally.

### Overview dashboard
![Overview dashboard](screenshots/overview.png)

### Model performance
![Model performance](screenshots/model-performance.png)

### Individual churn prediction
![Individual churn prediction](screenshots/prediction.png)

> Create a `screenshots/` folder in the repository and add your screenshots using the filenames above. You can change the filenames and image links to match your screenshots.

## Project workflow

1. Load the customer, internet-service, and churn datasets.
2. Merge the three datasets using `customerID`.
3. Convert selected Yes/No variables into binary values.
4. Create dummy variables for categorical service and account attributes.
5. Convert `TotalCharges` to numeric and remove rows with invalid or missing values.
6. Remove redundant dummy variables to reduce multicollinearity.
7. Split the data into training and test sets (70/30, `random_state=12`).
8. Use Recursive Feature Elimination (RFE) to select up to 15 features.
9. Fit a binomial Generalized Linear Model (logistic regression).
10. Classify customers using the notebook's final probability cutoff of **0.33**.

The Streamlit app displays customer churn summaries, test-set classification metrics, a confusion matrix, ROC curve, threshold trade-offs, and an interactive individual-customer prediction form.

## Repository structure

```text
telecom-churn-prediction/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── customer_data.csv
│   ├── internet_data.csv
│   └── churn_data.csv
└── screenshots/
    ├── overview.png
    ├── model-performance.png
    └── prediction.png
```

The `data/` directory is optional if you prefer to upload the CSV files through the app. Do not commit private or restricted datasets to GitHub. If the dataset has a separate license or usage terms, follow them.

## Dataset requirements

The app expects three CSV files:

| File | Required column |
|---|---|
| `customer_data.csv` | `customerID` |
| `internet_data.csv` | `customerID` |
| `churn_data.csv` | `customerID`, and the merged data must contain `Churn` |

The three files are merged on `customerID`. The merged data should contain the fields used by the original notebook, including customer demographics, services, contract/payment information, tenure, charges, and the `Churn` target.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually `http://localhost:8501`.

### 5. Upload the data

In the sidebar, upload all three source files:
- `customer_data.csv`
- `internet_data.csv`
- `churn_data.csv`

The app merges the files, preprocesses the data, and trains the model. You can then navigate through the dashboard tabs.

## Model evaluation

The app reports the following metrics on the held-out test set:

- **Accuracy:** overall proportion of correct classifications.
- **Precision:** proportion of predicted churners who actually churned.
- **Recall / Sensitivity:** proportion of actual churners correctly identified.
- **Specificity:** proportion of non-churners correctly identified.
- **ROC-AUC:** ability of the model to rank churners above non-churners.
- **Confusion matrix:** counts of true negatives, false positives, false negatives, and true positives.

The probability threshold is set to **0.33**, following the final cutoff selected in the notebook. The threshold trade-off chart allows comparison of accuracy, sensitivity, and specificity at other cutoffs.

## Important implementation note

The original notebook primarily reported model performance on the training data during model iteration. This app reports its headline metrics on a held-out test set so the displayed performance better reflects out-of-sample evaluation. As a result, the metrics may differ from those recorded in the notebook.

The model is retrained when the app session is initialized with the uploaded datasets. No pre-trained model file is required.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Statsmodels
- Matplotlib and Seaborn
- Streamlit

## Future improvements

- Persist the trained model and preprocessing metadata.
- Add cross-validation and hyperparameter tuning.
- Compare logistic regression with tree-based models.
- Add feature-importance and model-explanation views.
- Add batch scoring for a CSV of new customers.

## Disclaimer

This project is for educational and portfolio demonstration purposes. Predictions should not be used as the sole basis for customer-level business decisions.
