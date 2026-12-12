# Bug Fix Summary

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `apply_threshold` | Probability equal to the threshold returns 0 instead of 1. | Used `>` instead of `>=`. | Changed the comparison to `>=`. | I tested a probability of 0.5 and got 0 instead of 1. |
| 2 | `encode_labels` | Labels with uppercase letters or spaces cause a KeyError. | Labels were used without normalization. | Added `strip().lower()` before dictionary lookup. | I tested mixed-case labels and got a KeyError for Yes. |
| 3 | `split_and_scale` | Test data information leaks into preprocessing. | The scaler was fitted before splitting the dataset. | Fitted the scaler only on training data after splitting. | I checked the scaled training data and found that its mean was not zero. |
| 4 | `confusion_counts` | False positive and false negative counts are incorrect. | FP and FN counters were reversed. | Corrected the counter assignments. | My test expected (3,1,2,2) but returned (3,2,1,2). |
| 5 | `precision_recall` | The function raises ZeroDivisionError in some cases. | Division was performed without checking the denominator. | Added checks to return 0.0 when a denominator is zero. | I tested cases with no positive predictions or actual positives and got ZeroDivisionError. |
| 6 | `f1` | The calculated F1 score is incorrect. | Used arithmetic mean instead of harmonic mean. | Replaced the formula with the correct harmonic mean. | My test returned 0.75 instead of the expected 0.667. |

## Validation

- All six bugs have been fixed in separate Git commits.
- Each fix was verified using regression tests.
- All 25 automated tests passed.
