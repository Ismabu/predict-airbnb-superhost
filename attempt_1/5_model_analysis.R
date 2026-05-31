# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)


# Handle conflicts
tidymodels_prefer()

load("attempt_1/results/log_fit.rda")

model_results <- as_workflow_set(
  log = log_fit
)

model_results |> 
  collect_metrics() |>  
  filter(.metric == "roc_auc") |>  
  slice_max(mean, with_ties = F, by = wflow_id) |> 
  arrange(desc(mean)) |> 
  select(Model = wflow_id, roc_auc = mean, 'Std Error' = std_err, n) |> 
  knitr::kable()

# autoplot(tune_bt, metric = "roc_auc")
