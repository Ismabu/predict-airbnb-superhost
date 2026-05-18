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
svm_poly_model <- svm_poly(
  mode = "regression",
  cost = tune(),
  degree = tune(),
  scale_factor = tune()
) |> 
  set_engine("kernlab")

# define workflows ----

svm_poly <- workflow() |> 
  add_model(svm_poly_model) |> 
  add_recipe(recipe_linear)

svm_poly_yj <- workflow() |> 
  add_model(svm_poly_model) |> 
  add_recipe(recipe_linear_yj)

# hyperparameter tuning values ----
svm_poly_params <- extract_parameter_set_dials(svm_poly_model) |> 
  update(scale_factor = scale_factor(c(-3,-0.2)),
         cost = cost(c(-5,5)))

#define grid
svm_poly_grid <- grid_space_filling(svm_poly_params, size = 40)

# fit workflow/model ----
 
tic.clearlog() # clear log
tic("SVM-poly") # start clock

# tuning code in here
tune_svm_poly <- svm_poly |>
  tune_grid(
    resamples = airbnb_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_poly <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(tune_svm_poly, tictoc_svm_poly,
     file = "attempt_1/results/tune_svm_poly.rda")

# fit workflow/model ----

tic.clearlog() # clear log
tic("SVM-poly-yj") # start clock

# tuning code in here
tune_svm_poly_yj <- svm_poly_yj |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = svm_poly_grid,
    control = control_grid(save_workflow = T),
    metrics = metric_set(rmse)
  )

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_poly_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----

save(tune_svm_poly_yj, tictoc_svm_poly_yj,
     file = "attempt_1/results/tune_svm_poly_yj.rda")
