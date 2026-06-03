# L03 Variable Selection ----
# Train final model

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)
set.seed(123)

# Handle conflicts
tidymodels_prefer()

load("attempt_1/data_vars/airbnb_split_folds.rda")
# load("attempt_1/results/tune_bt.rda")
# load("attempt_1/results/tune_rf.rda")
load("attempt_1/results/log_fit.rda")

plan(multisession, workers = 15)

# final_flow_bt <- extract_workflow(tune_bt) |>
#   finalize_workflow(select_best(tune_bt, metric = "rmse"))
# 
# final_fit_bt <- fit(final_flow_bt, airbnb_train)
# 
# save(final_fit_bt, file = "attempt_1/results/final_fit_bt.rda")
# 
# ##-----
# 
# final_flow_rf <- extract_workflow(tune_rf) |>
#   finalize_workflow(select_best(tune_rf, metric = "rmse"))
# 
# final_fit_rf <- fit(final_flow_rf, airbnb_train)
# 
# save(final_fit_rf, file = "attempt_1/results/final_fit_rf.rda")

##-----

final_flow_log <- extract_workflow(log_fit) |>
  finalize_workflow(select_best(log_fit, metric = "roc_auc"))

final_fit_log <- fit(final_flow_log, airbnb_train)

save(final_fit_log, file = "attempt_1/results/final_fit_log.rda")