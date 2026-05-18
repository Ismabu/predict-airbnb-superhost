library(tidyverse)
library(tidymodels)
library(here)
library(tictoc)
library(future)
set.seed(123)

load(here("data/airbnb_split_folds.rda"))

load(here("attempt_1/recipes/recipe_linear.rda"))
load(here("attempt_1/recipes/recipe_linear_yj.rda"))

plan(multisession, workers = 15)

#defining linear model and workflow
lm_spec <- linear_reg() |> 
  set_engine("lm")

lm_wkflow <- workflow() |> 
  add_model(lm_spec) |> 
  add_recipe(recipe_linear)

#fitting resamples
tic.clearlog() # clear log
tic("Linear-model") # start clock

lm_fit <- fit_resamples(
  lm_wkflow,
  resamples = airbnb_folds,
  metrics = metric_set(mae),
  control = control_resamples(save_workflow = TRUE)
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_lm <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)
#saving
save(lm_fit, tictoc_lm,
     file = "attempt_1/results/lm_fit.rda")

#creating yj wkflow-----
lm_wkflow_yj <- workflow() |> 
  add_model(lm_spec) |> 
  add_recipe(recipe_linear_yj)

#fitting resamples
tic.clearlog() # clear log
tic("Linear-model-YJ") # start clock

lm_fit_yj <- fit_resamples(
  lm_wkflow_yj,
  resamples = airbnb_folds,
  metrics = metric_set(mae),
  control = control_resamples(save_workflow = TRUE)
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_lm_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)
#saving
save(lm_fit_yj, tictoc_lm_yj,
     file = "attempt_1/results/lm_fit_yj.rda")