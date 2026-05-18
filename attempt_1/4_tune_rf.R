# Define and fit ...

# load packages ----
library(tidyverse)
library(tidymodels)
library(xgboost)
library(here)
library(future)
library(tictoc)
set.seed(123)

# handle common conflicts
tidymodels_prefer()

# load training data

load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

# load pre-processing/feature engineering/recipe

load(here("attempt_1/recipes/recipe_tree.rda"))

# set up parallel processing
plan(multisession, workers = 15)

# model specifications ----

rf_spec <- 
  rand_forest(min_n = tune(), 
              mtry = tune(),
              trees = 1000) |> 
  set_engine('ranger') |> 
  set_mode("regression")

# define workflows ----

rf_wkflow <- workflow() |> 
  add_model(rf_spec) |> 
  add_recipe(recipe_tree)

# hyperparameter tuning values ----

rf_params <- extract_parameter_set_dials(rf_spec) |> 
  update(
    mtry = mtry(c(5,75))
  )

rf_grid <- grid_regular(rf_params, levels = 5) 

# fit workflows/models ----
tic.clearlog() # clear log
tic("RF") # start clock

tune_rf <- tune_grid(
  rf_wkflow, 
  resamples = airbnb_folds,
  grid = rf_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_rf, tictoc_rf, file = "attempt_1/results/tune_rf.rda")
