# L03 Variable Selection ----
# Train final model

# Load package(s) & set seed ----
library(tidymodels)
library(textrecipes)
library(bonsai)
library(tidyverse)
set.seed(123)

# Handle conflicts
tidymodels_prefer()

#loading objects
load("attempt_2/data_vars/airbnb_split_folds.rda")
load("attempt_2/results/tune_bt_lightgbm_tt.rda")
load("attempt_2/results/tune_bt_lightgbm_na2.rda")


### 2.0
#finalizing wflow
final_flow_bt_lgbm_tt <- extract_workflow(tune_bt_lightgbm_tt) |>
  finalize_workflow(select_best(tune_bt_lightgbm_tt, metric = "roc_auc"))

#fitting to training set
final_fit_bt_lgbm_tt <- fit(final_flow_bt_lgbm_tt, airbnb_train)

#saving model
save(final_fit_bt_lgbm_tt, file = "attempt_2/results/final_fit_bt_lgbm_tt.rda")

### 2.1.0
#finalizing wflow
final_flow_bt_lgbm_na2 <- extract_workflow(tune_bt_lightgbm_na2) |>
  finalize_workflow(select_best(tune_bt_lightgbm_na2, metric = "roc_auc"))

#fitting to training set
final_fit_bt_lgbm_na2 <- fit(final_flow_bt_lgbm_na2, airbnb_train)

#saving model
save(final_fit_bt_lgbm_na2, 
     file = "attempt_2/results/final_fit_bt_lgbm_na2.rda")

