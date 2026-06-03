## Sub-Folders / directories

- [data_vars/](data_vars): contains the data folds and variable selection lists for this attempt

- [recipes/](recipes): contains the recipes for this attempt

- [results/](results): contains the tuned models and finalized models for this attempt

## Files / scripts:

- `1_initial_setup.R`: initial data cleaning & forming of resamples
- `2_var_lasso.R`: lasso variable selection script
- `3_recipes.R`: feature engineering for various models
- `4_fit_log.R`: fitting of logistic regression to resamples
- `5_model_analysis.R`: analysis model fit to resamples
- `6_train_final_model.R`: fitting final model to training data 
- `7_assess_final_model.R`: predicting on test set and creating submission using final model 
