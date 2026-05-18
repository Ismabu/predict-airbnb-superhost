# L03 Variable Selection ----
# Define and fit ...

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(kernlab)
library(tictoc)
library(here)
library(future)

set.seed(123)
# Handle conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession, workers = 15)

# load resamples ----
load(here("attempt_1/data_vars/airbnb_split_folds.rda"))


# load preprocessing/recipe ----
load(here("attempt_1/recipes/recipe_linear.rda"))
load(here("attempt_1/recipes/recipe_linear_yj.rda"))

# model specifications ----
svm_radial_model <- svm_rbf(
  mode = "regression", 
  cost = tune(),
  rbf_sigma = tune()
) |>
  set_engine("kernlab")

# define workflows ----

svm_radial <- workflow() |> 
  add_model(svm_radial_model) |> 
  add_recipe(recipe_linear)

svm_radial_yj <- workflow() |> 
  add_model(svm_radial_model) |> 
  add_recipe(recipe_linear_yj)

# hyperparameter tuning values ----
svm_radial_params <- extract_parameter_set_dials(svm_radial_model)

#define grid
svm_radial_grid <- grid_space_filling(svm_radial_params, size = 40)

# fit workflow/model ----

tic.clearlog() # clear log
tic("SVM-radial") # start clock

# tuning code in here
tune_svm_radial <- svm_radial |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = svm_radial_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_radial <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(tune_svm_radial, tictoc_svm_radial,
     file = "attempt_1/results/tune_svm_radial.rda")

# fit workflow/model ----

tic.clearlog() # clear log
tic("SVM-radial-yj") # start clock

# tuning code in here
tune_svm_radial_yj <- svm_radial_yj |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = svm_radial_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_radial_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(tune_svm_radial_yj, tictoc_svm_radial_yj,
     file = "attempt_1/results/tune_svm_radial_yj.rda")
