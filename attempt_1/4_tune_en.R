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
elastic_spec <- linear_reg(penalty = tune(), mixture = tune()) |>
  set_engine("glmnet")
# define workflows ----

elastic_wkflow <- workflow() |>
  add_model(elastic_spec) |>
  add_recipe(recipe_linear)

elastic_wkflow_yj <- workflow() |> 
  add_model(elastic_spec) |> 
  add_recipe(recipe_linear_yj)

# hyperparameter tuning values ----

elastic_params <- extract_parameter_set_dials(elastic_spec) |>
  update(
    penalty = penalty(c(-5, 0)),
    mixture = mixture(c(0,1))
  )

elastic_grid <- grid_regular(
  extract_parameter_set_dials(elastic_spec),
  levels = c(20,10)
  )

# fit workflows/models ----

tic.clearlog() # clear log
tic("EN") # start clock

tune_en <- tune_grid(
  elastic_wkflow,
  resamples = airbnb_folds,
  grid = elastic_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_en, tictoc_en, file = "attempt_1/results/tune_en.rda")

# fit workflows/models ----

tic.clearlog() # clear log
tic("EN-YJ") # start clock

tune_en_yj <- tune_grid(
  elastic_wkflow_yj, 
  resamples = airbnb_folds,
  grid = elastic_grid,
  control = control_grid(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en_yj <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_en_yj, tictoc_en_yj, file = "attempt_1/results/tune_en_yj.rda")


