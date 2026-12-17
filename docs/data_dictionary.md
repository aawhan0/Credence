# UCI Default of Credit Card Clients — data dictionary

Source: [UCI Machine Learning Repository, dataset 350](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients).

The dataset contains 30,000 observations and 25 columns: 23 explanatory variables, an ID field, and the next-month default target. The records describe credit-card clients in Taiwan and payment activity from April through September 2005. Amounts are in New Taiwan dollars (NTD).

The UCI API supplies the explanatory variables as `X1`–`X23` and the target as `Y`. Credence maps those feature labels to the semantic names shown below and maps the target to `default.payment.next.month` during ingestion.

## Field groups

| Field(s) | Meaning | Treatment in Credence |
|---|---|---|
| `ID` | Client row identifier | Excluded from model features |
| `LIMIT_BAL` | Credit limit | Numeric |
| `SEX`, `EDUCATION`, `MARRIAGE` | Demographic category codes | Categorical in the model |
| `AGE` | Age in years | Numeric |
| `PAY_0`, `PAY_2`–`PAY_6` | Repayment-status codes from September back to April 2005 | Categorical in the model |
| `BILL_AMT1`–`BILL_AMT6` | Monthly bill statement amounts | Numeric |
| `PAY_AMT1`–`PAY_AMT6` | Monthly previous-payment amounts | Numeric |
| `default.payment.next.month` | Whether the client defaulted in the next month (1 = yes, 0 = no) | Binary target |

## Repayment-status fields

The UCI documentation identifies `PAY_0` as the repayment status in September 2005, `PAY_2` as August, and continues backwards through `PAY_6` for April. The documented scale includes -1 for payment made duly and positive values for delays from one month up to nine months or more.

Credence retains the supplied codes and treats the fields as categorical features. It does not impose an ordinal distance between the codes or silently remap undocumented values. The portfolio view exposes `PAY_0` as a descriptive cohort, using the values supplied by the dataset.

## Target and limitations

The target is a historical next-month outcome. It is not a current credit-risk estimate. The dataset includes demographic fields; any model using these fields can reflect group differences. Credence has not performed a fairness assessment, and its models are educational baselines only.

The UCI repository reports no missing values for this dataset. Credence still runs the same validation checks on every source because uploaded CSV files may differ from the original dataset.
