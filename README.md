# Predicting Subscription Churn using Feature Importance-Driven Segmentation

## Overview

This project analyzes customer data from a subscription service to predict churn and identify key customer segments at high risk.  The analysis utilizes feature importance techniques to understand which customer characteristics are most strongly associated with churn. This allows for the development of targeted retention strategies based on the relative importance of predictive features, enabling more effective resource allocation and improved customer retention.

## Technologies Used

* Python 3.x
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

## How to Run

1. **Install Dependencies:**  Navigate to the project directory in your terminal and install the required Python packages using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Analysis:** Execute the main script using:

   ```bash
   python main.py
   ```

## Example Output

The script will print key analysis results to the console, including:

* Summary statistics of the dataset.
* Feature importance scores from the chosen churn prediction model.
* Performance metrics (e.g., accuracy, precision, recall, F1-score) of the model.

Additionally, the script generates the following visualization:

* `churn_segmentation.png`: A visualization (e.g., a bar chart or heatmap) illustrating the identified customer segments and their associated churn probabilities.  This plot visually represents the feature importance and its impact on churn prediction.

The specific output details will depend on the data used and model chosen, but the general structure will remain consistent.  Consult the code for more specific details on the output variables.