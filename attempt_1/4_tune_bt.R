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
bt_spec <- 
  boost_tree( 
    min_n = tune(),
    mtry = tune(),
    learn_rate = tune(),
    trees = tune()
  ) |> 
  set_engine("xgboost") |> 
  set_mode("regression")

# define workflows ----

bt_wkflow <- workflow() |> 
  add_model(bt_spec) |> 
  add_recipe(recipe_tree)

# hyperparameter tuning values ----

bt_params <- extract_parameter_set_dials(bt_spec) |> 
  update(
    mtry = mtry(c(5,75)), 
    learn_rate = learn_rate(c(-5, -0.2)),
    trees = trees(c(500, 1500))
  )

bt_grid <- grid_regular(bt_params, levels = 4)

# fit workflows/models ----
tic.clearlog() # clear log
tic("BT") # start clock

tune_bt <- tune_grid(
  bt_wkflow, 
  resamples = airbnb_folds,
  grid = bt_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_bt, tictoc_bt, file = "attempt_1/results/tune_bt.rda")
