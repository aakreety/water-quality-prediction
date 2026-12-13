# About the prediction model in this project

## Task
The model predicts the daily median pH of water from 11 daily measurements: the maximum, minimum and mean specific conductance, the maximum and minimum pH, the maximum, mean and minimum dissolved oxygen, and the mean, minimum and maximum water temperature.

## Approach
The dataset has 37 rows per sample. A separate Random Forest regressor (100 trees) with its own standard scaler is trained for each row, using the original train/test split of the dataset. Performance is measured with R² and mean squared error on the test samples.

## Most important feature
Across the row models, the maximum daily dissolved oxygen is by far the most important feature for predicting median pH. This is consistent with photosynthesis raising both dissolved oxygen and pH during the day.

## Limitations
The models are trained on one dataset and may not generalize to other water systems or stations. They predict median pH from measurements of the same day, so they are useful for filling gaps or checking sensors, not for forecasting future days.
