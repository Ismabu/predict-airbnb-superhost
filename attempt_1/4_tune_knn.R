# Define and fit ...

# load packages ----
library(tidyverse)
library(tidymodels)
library(future)
library(here)
library(tictoc)
set.seed(123)

# handle common conflicts
tidymodels_prefer()

# load training data

load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

# load pre-processing/feature engineering/recipe

load(here("attempt_1/recipes/recipe_linear.rda"))
load(here("attempt_1/recipes/recipe_linear_yj.rda"))

# set up parallel processing

plan(multisession, workers = 15)


# model specifications ----

knn_spec <- nearest_neighbor(neighbors = tune()) |> 
  set_engine("kknn") |> 
  set_mode("regression")

# define workflows ----

knn_wkflow <- workflow() |>
  add_model(knn_spec) |>
  add_recipe(recipe_linear)

knn_wkflow_yj <- workflow() |>
  add_model(knn_spec) |>
  add_recipe(recipe_linear_yj)

# hyperparameter tuning values ----

knn_params <- extract_parameter_set_dials(knn_spec) |>
  update(
    neighbors = neighbors(c(20, 60))
  )

knn_grid <- grid_regular(knn_params, levels = 20) 

# fit workflows/models ----
tic.clearlog() # clear log
tic("Knn") # start clock

tune_knn <- tune_grid(
  knn_wkflow,
  resamples = airbnb_folds,
  grid = knn_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_knn, tictoc_knn, file = "attempt_1/results/tune_knn.rda")

# fit workflows/models ----
tic.clearlog() # clear log
tic("Knn-yj") # start clock

tune_knn_yj <- tune_grid(
  knn_wkflow_yj, 
  resamples = airbnb_folds,
  grid = knn_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_knn_yj, tictoc_knn_yj, file = "attempt_1/results/tune_knn_yj.rda")

