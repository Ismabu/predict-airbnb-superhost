# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)

# Handle conflicts
tidymodels_prefer()

#loading objects
load(here("attempt_2/results/tune_bt_lightgbm_tt.rda"))
load(here("attempt_2/results/tune_bt_lightgbm_na.rda"))
load(here("attempt_2/results/tune_bt_lightgbm_na2.rda"))

#creating wflow set
model_results <- as_workflow_set(
  bt_tt = tune_bt_lightgbm_tt,
  bt_na2= tune_bt_lightgbm_na2
)

#creating results table
model_results |> 
  collect_metrics() |>  
  filter(.metric == "roc_auc") |>  
  slice_max(mean, with_ties = F, by = wflow_id) |> 
  arrange(desc(mean)) |> 
  select(Model = wflow_id, roc_auc = mean, 'Std Error' = std_err) |> 
  knitr::kable()

autoplot(tune_bt_lightgbm_na2, metric = "roc_auc")
select_best(tune_bt_lightgbm_na2, metric = "roc_auc")
autoplot(tune_bt_lightgbm_tt, metric = "roc_auc")
select_best(tune_bt_lightgbm_tt, metric = "roc_auc")
