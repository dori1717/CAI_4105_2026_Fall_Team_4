# Challenge 3 — Rating Prediction
## Data Preparation and Validation

We checked the 7,500 training ratings for missing values, duplicate IDs,
repeated user–item pairs, and ratings outside the 1–5 scale. The training
data cover 200 users and 200 items, with 81.25% of possible pairs unobserved.

We reserved 1,500 ratings for final holdout evaluation and used stratified
5-fold cross-validation on the remaining 6,000 ratings. The shared splits
are in `validation_folds.csv`. Fold 0 is the holdout, and folds 1–5 are for
cross-validation.

The global-mean baseline achieved a mean CV RMSE of **0.9988** across
the five folds (SD **0.0013**).
