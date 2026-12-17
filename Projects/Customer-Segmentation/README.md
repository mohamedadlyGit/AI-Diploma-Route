# Customer segmentation

K-Means assigns one segment per customer using five fields. The saved model includes the fitted encoders, scaler and cluster centers.

| Field | Customer profile | Model input |
| --- | --- | --- |
| Quantity | Total units purchased | StandardScaler |
| Returns | Total units returned | StandardScaler |
| UnitPrice | Mean unit price across invoice lines | StandardScaler |
| Description | Product descriptions joined across invoice lines | TF-IDF |
| Country | Most frequent country across invoice lines | One-hot encoding |

The training workbook produces 2,018 features for 4,370 customers. All 2,018 features go into K-Means. PCA reduces the data to two dimensions for the scatter plot only.

## Setup

From this folder in PowerShell, create an environment and install the dependencies. The project was tested with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Predict a segment

Select the environment in VS Code and run `model/predict.py` to see a sample prediction. To use the same function from Python, run this example from the project folder.

```python
from model import inference

result = inference({
    "Quantity": 900,
    "Returns": 15,
    "UnitPrice": 2.55,
    "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
    "Country": "United Kingdom",
})
print(result)
```

For multiple profiles, pass a DataFrame with the same five columns and one row per customer. An optional unique `CustomerID` becomes the index. All five fields are required. New countries and words outside the fitted vocabulary are ignored during encoding.

## Predict from invoice lines

```python
import pandas as pd
from model import inference

lines = pd.read_excel("notebook_and_data/Online Retail.xlsx")
customers = inference(lines)
print(customers[["Cluster", "Segment"]].head())
```

Raw invoice lines use `CustomerID`, signed `Quantity`, `UnitPrice`, `Description` and `Country`. Omit `Returns` for raw lines because its presence indicates aggregated profiles. Preprocessing skips missing customer IDs or descriptions, nonpositive prices and quantities above 60,000 in absolute value. Negative quantities become returned units.

## Training results

| Cluster | Segment | Customers |
| --- | --- | ---: |
| 0 | Typical buyers | 4,348 |
| 1 | High-volume buyers | 20 |
| 2 | High unit-price customers | 2 |

With standard scaling, very large quantities and prices strongly influence the result. The two small clusters describe unusual records. A high unit price alone does not establish high total spending.

## Rebuild the model

Open `notebook_and_data/customer_segmentation.ipynb` and run all cells with the project environment selected. The workbook should be beside the notebook. The last cell saves `model/customer_segmentation.joblib`. If the training data changes, check the cluster profiles before reusing the segment names.
