# California House Price Prediction

Predicting the median house value of California districts from census features,
comparing a Linear Regression baseline with a Random Forest.

## Data
- Source: California Housing dataset (scikit-learn), 20,640 districts, 8 features.
- Target: `MedHouseVal` (median house value, in units of $100,000).
- Features: median income, house age, average rooms/bedrooms/occupancy,
  population, latitude, longitude.
- No missing values.

## Data cleaning
Each row is a district (not a single house). 1,268 rows (6.1%) were removed,
leaving 19,372.

| Filter | Reason |
|---|---|
| Value < 5.00001 | 965 districts have a capped value (true price is "≥ $500k"), so the label is inaccurate |
| AveRooms ≤ 10 | Unstable averages in districts with very few households |
| AveBedrms ≤ 10 | Same reason |
| AveOccup ≤ 10 | Likely non-residential blocks (hypothesis, not verified) |
| Population ≤ 8000 | Removes only the most extreme districts (0.3%) |

The 1.5×IQR rule was tested but rejected: it flagged too many normal districts.

## Models
Train/test split: 80/20 (15,497 / 3,875 rows), `random_state=42`.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.4354 | 0.5875 | 0.636 |
| Random Forest (100 trees) | 0.3018 | 0.4551 | 0.7816 |

MAE of 0.3018 means an average error of about $30,000.

## Findings
- Median income is the strongest feature (importance 0.45).
- Latitude and longitude together account for about 22% of importance, although
  their linear correlation with price is near zero: location matters, but non-linearly.
- Limiting tree depth did not improve the test score, so the default was kept.

## Limitations
- Capped districts were removed, so the model is not meant for values above $500k.
  Even so, it tends to under-predict the most expensive districts.
- Random Forest overfits: R² is 0.97 on train vs 0.78 on test.
- Results come from a single 80/20 split. The tree depth was compared on the test set,
  so the reported score may be slightly optimistic.
- The dataset is old census data, so the model does not reflect current prices.

## Files
- `house-price-prediction.ipynb`: full analysis
- `random_forest_model.joblib`: trained model (31.5 MB)
