# L03 Variable Selection ----
# Train final model

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)

# Handle conflicts
tidymodels_prefer()

load(here("data/airbnb_split_folds.rda"))
load(here("attempt_1/results/tune_bt.rda"))
load(here("attempt_1/results/tune_rf.rda"))
load(here("attempt_1/results/tune_nn.rda"))


final_flow_bt <- extract_workflow(tune_bt) |>
  finalize_workflow(select_best(tune_bt, metric = "rmse"))

final_fit_bt <- fit(final_flow_bt, airbnb_train)

save(final_fit_bt, file = "attempt_1/results/final_fit_bt.rda")

##-----

final_flow_rf <- extract_workflow(tune_rf) |>
  finalize_workflow(select_best(tune_rf, metric = "rmse"))

final_fit_rf <- fit(final_flow_rf, airbnb_train)

save(final_fit_rf, file = "attempt_1/results/final_fit_rf.rda")

##-----

final_flow_nn <- extract_workflow(tune_nn) |>
  finalize_workflow(select_best(tune_nn, metric = "rmse"))

final_fit_nn <- fit(final_flow_nn, airbnb_train)

save(final_fit_nn, file = "attempt_1/results/final_fit_nn.rda")