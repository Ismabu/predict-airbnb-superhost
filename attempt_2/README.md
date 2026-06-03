## Disclaimer

Due to the organization of this repository, this attempt contains a large number
of different models which could be considered individual attempts, however only 
a small amount resulted in submissions. All share the same data cleaning and 
therefore were combined in this attempt folder

## Sub-Folders / directories

- [data_vars/](data_vars): contains the data folds for this attempt

- [recipes/](recipes): contains all of the recipes for this attempt

- [results/](results): contains all of the tuned models and finalized models for this attempt

## Files / scripts:

- `1_initial_setup.R`: initial data cleaning & forming of resamples
- `3_recipes.R`: feature engineering for various models
- `4_tune_bt.R`: tuning boosted tree models and fitting to resamples 
- `5_model_analysis.R`: analysis/comparison of models fit to resamples, final model selection
- `6_train_final_model.R`: fitting final models to training data
- `7_assess_final_model.R`: predicting on test set and creating submissions using final models 

