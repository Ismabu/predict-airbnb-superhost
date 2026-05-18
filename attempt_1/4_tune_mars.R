# L05 Feature Engineering II ----
# Tuning for MARS model(s) ----

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(tictoc)
library(here)
library(future)


set.seed(123)
# Handle conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession, workers = 10)

# load resamples ----
load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

# load preprocessing/recipe ----
load(here("attempt_1/recipes/recipe_mars.rda"))
load(here("attempt_1/recipes/recipe_mars_yj.rda"))

# model specifications ----
mars_model <- mars(
  mode = "regression", # or "regression"
  num_terms = tune(),
  prod_degree = tune()
) |>
  set_engine("earth")

# define workflow ----
mars_wkflow <- workflow() |> 
  add_model(mars_model) |> 
  add_recipe(recipe_mars)

mars_yj_wkflow <- workflow() |> 
  add_model(mars_model) |> 
  add_recipe(recipe_mars_yj)

# hyperparameter tuning values ----
mars_params <- extract_parameter_set_dials(mars_wkflow) |> 
  update(
    num_terms = num_terms(c(5,50))
  )

mars_grid <- grid_regular(mars_params, 
                                levels = c(num_terms = 10,
                                           prod_degree = 2))

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("MARS") # start clock

# tuning code in here
tune_mars <- mars_wkflow |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = mars_grid,
    control = control_grid(save_workflow = T)
  )
toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_mars, tictoc_mars,
     file = "attempt_1/results/tune_mars.rda")

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("MARS-yj") # start clock

# tuning code in here
tune_mars_yj <- mars_yj_wkflow |> 
  tune_grid(
    resamples = airbnb_folds,
    grid = mars_grid,
    control = control_grid(save_workflow = T)
  )
toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows & runtime info) ----
save(tune_mars_yj, tictoc_mars_yj,
     file = "attempt_1/results/tune_mars_yj.rda")
