# L04 Feature Engineering I ----
# Single layer neural net tuning, complex imputation ----

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(tictoc)
library(future)
library(here)
library(nnet)


set.seed(123)
# Handle conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession, workers = 15)

# load resamples ----
load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

# load preprocessing/recipe ----
load(here("attempt_1/recipes/recipe_nn.rda"))
load(here("attempt_1/recipes/recipe_nn_yj.rda"))

# model specifications ----
nn_spec <- mlp(
  mode = "regression", # or regression
  hidden_units = tune(),
  penalty = tune()
) |>
  set_engine("nnet")

# define workflow ----
nn_wkflow <- workflow() |> 
  add_model(nn_spec) |> 
  add_recipe(recipe_nn)

nn_wkflow_yj <- workflow() |> 
  add_model(nn_spec) |> 
  add_recipe(recipe_nn_yj)

# hyperparameter tuning values ----
nn_params <- extract_parameter_set_dials(nn_spec) |> 
  update(penalty = penalty(c(-5,0)))

#define grid
nn_grid <- grid_regular(nn_params, levels = 20)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("NN") # start clock

# tuning code in here
tune_nn <- nn_wkflow |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = nn_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )
toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_nn, tictoc_nn,
     file = "attempt_1/results/tune_nn.rda")

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("NN-yj") # start clock

# tuning code in here
tune_nn_yj <- nn_wkflow |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = nn_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )
toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_nn_yj, tictoc_nn_yj,
     file = "attempt_1/results/tune_nn_yj.rda")
