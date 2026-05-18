library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(future)
set.seed(123)

load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

load(here("attempt_1/recipes/recipe_linear.rda"))
# load(here("attempt_1/recipes/recipe_linear_yj.rda"))

plan(multisession, workers = 15)

#defining linear model and workflow
log_spec <- logistic_reg() |> 
  set_engine("glm") |> 
  set_mode("classification")

log_wkflow <- workflow() |> 
  add_model(log_spec) |> 
  add_recipe(recipe_linear)

#fitting resamples
tic.clearlog() # clear log
tic("logistic-model") # start clock

log_fit <- fit_resamples(
  log_wkflow,
  resamples = airbnb_folds,
  control = control_resamples(save_workflow = TRUE)
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_log <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)
#saving
save(log_fit, tictoc_log,
     file = "attempt_1/results/log_fit.rda")

# #creating yj wkflow-----
# log_wkflow_yj <- workflow() |> 
#   add_model(log_spec) |> 
#   add_recipe(recipe_logistic_yj)
# 
# #fitting resamples
# tic.clearlog() # clear log
# tic("logistic-model-YJ") # start clock
# 
# log_fit_yj <- fit_resamples(
#   log_wkflow_yj,
#   resamples = airbnb_folds,
#   control = control_resamples(save_workflow = TRUE)
# )
# 
# toc(log = TRUE)
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_log_yj <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# #saving
# save(log_fit_yj, tictoc_log_yj,
#      file = "attempt_1/results/log_fit_yj.rda")