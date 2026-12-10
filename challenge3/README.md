# Challenge 3 — Rating Prediction

## Approach
1. Prepare the data and establish validation strategy
2. Develop mean-based baseline for comparison
3. Develop the rest of the required models, improve them through tuning, and evaluate their performance using RMSE as the primary metric
4. Compile results, select and train the final model for predictions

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

| Model | Best Settings |
|---|---|
| Mean-based baseline | Global training mean |
| User-based KNN | k=30, MSD similarity, shrinkage=2 |
| Item-based KNN | k=40, cosine similarity, shrinkage=0 |
| Matrix factorization | 100 latent factors, reg=0.2, 150 epochs (lr=0.005) |

## Final Model
