# Challenge 3 — Rating Prediction

**Team 4 · Dariya, Bakai, Niyaz, and Rimma**

- **Final notebook:** [04_final_model.ipynb](04_final_model.ipynb)
- **Final predictions:** [predictions.csv](predictions.csv)

## Approach
1. Prepare the data and establish validation strategy
2. Develop mean-based baseline for comparison
3. Develop the rest of the required models, improve them through tuning, and evaluate their performance using RMSE as the primary metric
4. Compile results, select and train the final model for predictions

## Files

| File | Content |
| --- | --- |
| `04_final_model.ipynb` | Final notebook: the complete workflow from loading the data to `predictions.csv` |
| `predictions.csv` | Final predictions (`ID`, `rating`) for the 2,500 test observations |
| `01_data_preparation_validation.ipynb` | Data checks, exploration, validation folds, and the mean-based baseline |
| `02_knn_collaborative_filtering.ipynb` | User-based and item-based KNN with grid search |
| `03_matrix_factorization.ipynb` | Matrix factorization with grid search |
| `validation_folds.csv` | Shared validation split (fold 0 = holdout, folds 1–5 = cross-validation) |
| `knn_tuning_results.csv`, `mf_tuning_results.csv` | Grid search results saved by notebooks `02` and `03` |
| `challenge3_train.csv`, `challenge3_test.csv` | Training and test data |
| `requirements.txt` | Pinned Python packages |

The individual notebooks `01` to `03` show how each part was developed.
The final notebook repeats their steps on the same validation folds, so
it is the only notebook that needs to be run.

## Data and Setup

The results were produced with Python 3.14.

1. `challenge3_train.csv` and `challenge3_test.csv` are in this folder,
   next to the notebooks. If they are missing, download them from the
   Challenge 3 assignment in Canvas and place them here.
2. Install the dependencies from this folder:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   Matrix factorization uses the `scikit-surprise` package, which is
   included in `requirements.txt`.
3. Start JupyterLab with `jupyter lab`, open `04_final_model.ipynb`, and
   run the cells from top to bottom. The notebook takes about two minutes
   and writes `predictions.csv` into this folder.

Random seeds are fixed, so a rerun reproduces the same validation results
and the same `predictions.csv`.

## Data Preparation and Validation Strategy

We checked the 7,500 training ratings for missing values, duplicate IDs,
repeated user–item pairs, and ratings outside the 1–5 scale. The training
data cover 200 users and 200 items, with 81.25% of possible pairs unobserved.

We reserved 1,500 ratings for final holdout evaluation and used stratified
5-fold cross-validation on the remaining 6,000 ratings. The shared splits
are in `validation_folds.csv`. Fold 0 is the holdout, and folds 1–5 are for
cross-validation. Fold 0 is never used during development for fitting or 
tuning; it is reserved for a final evaluation of the models' performance on unseen 
ratings.

The global-mean baseline achieved a mean CV RMSE of **0.9988** across
the five folds (SD **0.0013**).

## Models Evaluated

| Model | Best Settings | CV RMSE (folds 1–5) | Holdout RMSE (fold 0) |
|---|---|---|---|
| Mean-based baseline | Global training mean | 0.9988 | 0.9987 |
| User-based KNN | k=30, MSD similarity, shrinkage=2 | 0.9163 | 0.9137 |
| Item-based KNN | k=40, cosine similarity, shrinkage=0 | 0.9113 | 0.9107 |
| Matrix factorization | 100 latent factors, reg=0.2, 150 epochs (lr=0.005) | 0.9039 | 0.8961 |

Additional models and strategies investigated in the final notebook:

| Model | Settings | CV RMSE (folds 1–5) | Holdout RMSE (fold 0) |
|---|---|---|---|
| Bias model | Global mean + user effect + item effect, shrinkage=5 for both | 0.9061 | 0.9067 |
| **Matrix factorization, 10 seeds (final model)** | Tuned settings, mean of 10 random seeds | **0.9031** | **0.8961** |
| Blend | Linear blend of matrix factorization, item-based KNN, and user-based KNN | 0.9022 | 0.8985 |

All CV scores use the same five folds. The holdout scores come from models
fitted on the 6,000 development ratings and scored once on fold 0, after
the final model had been selected.

The numbers are those of the final notebook. For user-based KNN the CV RMSE
is 0.9163 there and 0.9162 in notebook `02`: the final notebook breaks ties
between equally similar neighbors in a fixed order, so that the result does
not depend on the machine.

## Final Model

**Matrix factorization** (biased SVD from `scikit-surprise`) with 100 latent
factors, regularization 0.2, 150 epochs, and learning rate 0.005,
**averaged over 10 random seeds**.

- **Final validation performance:** CV RMSE **0.9031** (standard deviation
  0.0161 across the five folds) and holdout RMSE **0.8961**, against 0.9988
  for the global-mean baseline.
- **Why this model:** it has the lowest CV RMSE of the individual models
  and is better than both KNN models in all five folds. On the holdout it
  is clearly better than the KNN models and the bias model.
- **Why averaging over seeds:** the score of a single model changes with
  the random seed (CV RMSE 0.9030 to 0.9055). The average of 10 models
  removes this dependence and is better than nine of the ten single models.
- **Why not the blend:** it is only 0.001 better in cross-validation, not
  consistently across folds, and it is not better on the holdout. The gain
  does not justify three models and an extra layer of validation.
- **Main finding:** user and item effects explain almost all of the
  improvement over the global mean. The latent factors add a small gain
  that grows with the amount of training data.

The final model was refitted on all 7,500 training ratings to produce
`predictions.csv` (2,500 rows, columns `ID` and `rating`, values between
1 and 5, not rounded).
