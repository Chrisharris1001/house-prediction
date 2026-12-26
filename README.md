# House Price Prediction

A neural network that predicts house sale prices from 12 input columns, built with Python and scikit-learn. This was an individual university coursework project, completed in May 2024. The code is published as it was submitted.

## Problem

Given details of a house, such as its lot size, zoning, year built and basement area, predict its `SalePrice`.

## Data

`dataset1/HousePricePrediction.csv` has 2,919 rows and 13 columns:

| Column | Meaning |
|---|---|
| `Id` | Record identifier |
| `MSSubClass` | Type of dwelling (code) |
| `MSZoning` | Zoning classification |
| `LotArea` | Lot size in square feet |
| `LotConfig` | Lot configuration |
| `BldgType` | Building type |
| `OverallCond` | Overall condition rating |
| `YearBuilt` | Construction year |
| `YearRemodAdd` | Remodel year |
| `Exterior1st` | Exterior covering |
| `BsmtFinSF2` | Type 2 finished basement area in square feet |
| `TotalBsmtSF` | Total basement area in square feet |
| `SalePrice` | Target to predict |

Only 1,460 rows have a `SalePrice`. See [Limitations](#limitations).

`dataset1/new_data.csv` holds the same 2,919 houses without the `SalePrice` column. The scripts use it to show how predictions are made and saved.

## Method

1. Fill missing numbers with the column mean and missing categories with the most common value.
2. One-hot encode the categorical columns.
3. Split the data 80/20 into training and validation sets.
4. Standardise the features (`project6.py` and `project7.py`).
5. Train an `MLPRegressor`, using `GridSearchCV` in `project6.py` and `project7.py`.
6. Measure the mean absolute error (MAE) on the validation set.
7. Retrain on all rows, save the model and write predictions to a CSV file.

## Results

| Script | What changed | Hidden layers | Validation MAE | R² on training data |
|---|---|---|---|---|
| `project2.py` | First version, no scaling or tuning | 100, 50 | 25,270 | 0.46 |
| `project6.py` | Added scaling and a grid search over 48 combinations | 100, 100 | 25,065 | 0.60 |
| `project7.py` | Final version, larger network | 150, 200 | **22,953** | 0.76 |

The scripts print the last column as "Accuracy". It is the R² score of the final model on the same rows it was trained on, so it overstates how well the model predicts new houses. On the validation set, the `project7.py` network scores an R² of 0.61.

![Predicted sale price by house Id for the final model](images/final_predictions.png)

*Predictions from the final model, by house `Id`. They flatten out after about 1,460, where the real prices end.*

## Limitations

- **Half of the prices are not real.** 1,459 of the 2,919 rows have no `SalePrice`, and the scripts fill them with the average price. This affects both training and the scores above. With the same network trained and tested only on houses with real prices, the validation MAE is 30,069 and R² is 0.68.
- **`Id` is used as an input**, although it says nothing about a house.
- **Training stops at the iteration limit**, so scikit-learn warns that the network has not fully converged.

A next version could drop the rows without a price, remove `Id`, and compare the network with simpler models such as a random forest.

## Run it

The versions in `requirements.txt` are the ones the project was built with, on Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python project7.py
```

Run the scripts from the repository root. `project6.py` and `project7.py` can take a few minutes. Each script opens a plot and saves its model (`.pkl`) and predictions (`.csv`) in the same folder.

## Credits

The project took some inspiration from the GeeksforGeeks tutorial [House Price Prediction using Machine Learning in Python](https://www.geeksforgeeks.org/house-price-prediction-using-machine-learning-in-python/).

The dataset came from [this spreadsheet](https://docs.google.com/spreadsheets/d/1caaR9pT24GNmq3rDQpMiIMJrmiTGarbs/edit#gid=1150341366).
