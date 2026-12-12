# 1. What the model does

This model predicts whether a broadband customer is likely to discontinue their service. It helps Malligai Fibernet identify customers who may leave and contact them in advance to improve customer retention.

# 2. Data

The original dataset contained 621 customer records. After cleaning, 600 valid records remained. Eight features were selected for model training. The dataset was split into 450 training records and 150 testing records. Missing speed values were handled using median imputation based only on training data.

# 3. Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

The balanced logistic regression model achieved a five-fold cross-validation F1 score of 0.527 ± 0.055.

I prefer balanced logistic regression because it identified 24 out of 40 customers who churned. Although its accuracy is lower, missing a customer is more costly than making an additional retention call.

The leakage experiment achieved high accuracy because final_bill_raised contains information related to the customer's departure. Therefore, this feature is excluded from the recommended model.

# 4. Fairness check

Rural customers had a recall of 0.500, while urban customers had a recall of [verified Urban recall]. This difference may be caused by differences in customer behaviour, other input features or limited data. Group performance should be monitored regularly to improve fairness.

# 5. Limitations and safe use

The model was trained on a small dataset and may not perform equally well on new customer data. Its predictions should support human decisions rather than replace them. The model should not be used to deny services or discriminate against customers.