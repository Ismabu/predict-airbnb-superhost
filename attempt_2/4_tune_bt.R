# Define and fit ...

# load packages ----
library(tidyverse)
library(tidymodels)
library(lightgbm)
library(bonsai)
library(finetune)
library(embed)
library(stopwords)
library(textrecipes)
library(future)
library(tictoc)
set.seed(123)

# handle common conflicts
tidymodels_prefer()

# load training data

load("attempt_2/data_vars/airbnb_split_folds.rda")

# load pre-processing/feature engineering/recipe

load("attempt_2/recipes/recipe_tree_lightgbm_tt.rda")
load("attempt_2/recipes/recipe_tree_lightgbm_na.rda")


# set up parallel processing
plan(multisession, workers = 10)

#### LIGHT GBM 2 (TOKENS TUNING) ##########################################

# model specifications ----
bt_spec <-
  boost_tree(
    min_n = tune(),
    mtry = tune(),
    learn_rate = tune(),
    trees = tune(),
    tree_depth = tune(),
    stop_iter = 50
  ) |>
  set_engine("lightgbm") |>
  set_mode("classification")

# define workflows ----

# bt_wkflow_lightgbm_tt <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(recipe_tree_lightgbm_tt)

# hyperparameter tuning values ----

bt_params_tt <- extract_parameter_set_dials(bt_wkflow_lightgbm_tt) |>
  update(
    mtry = mtry(c(5,100)),
    learn_rate = learn_rate(c(-3, -0.5)),
    trees = trees(c(750, 3250)),
    tree_depth = tree_depth(c(5,10)),
    amenities_tokens = max_tokens(c(25, 250)),
    description_tokens = max_tokens(c(25, 150)),
    host_about_tokens = max_tokens(c(25, 200))
  )

bt_grid <- grid_space_filling(bt_params_tt, size = 50)

# fit workflows/models ----
tic.clearlog() # clear log
tic("BT-lightgbm-tt") # start clock

tune_bt_lightgbm_tt <- tune_race_anova(
  bt_wkflow_lightgbm_tt,
  resamples = airbnb_folds,
  grid = bt_grid,
  metrics = metric_set(roc_auc),
  control = control_race(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_lightgbm_tt <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# write out results (fitted/trained workflows) ----
save(tune_bt_lightgbm_tt, tictoc_bt_lightgbm_tt,
     file = "attempt_2/results/tune_bt_lightgbm_tt.rda")

#### LIGHT GBM 5 (No Imputation) ######################################

# bt_spec_na <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune()) |>
#   set_mode("classification")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_na <- workflow() |>
#   add_model(bt_spec_na) |>
#   add_recipe(recipe_tree_lightgbm_na)
# 
# # hyperparameter tuning values ----
# 
# bt_params_na <- extract_parameter_set_dials(bt_wkflow_lightgbm_na) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12)),
#     num_leaves = num_leaves(c(25,200))
#   )
# 
# bt_grid_na <- grid_space_filling(bt_params_na, size = 60)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-na") # start clock
# 
# tune_bt_lightgbm_na <- tune_grid(
#   bt_wkflow_lightgbm_na,
#   resamples = airbnb_folds,
#   grid = bt_grid_na,
#   metrics = metric_set(roc_auc),
#   control = control_grid(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_na <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_na, tictoc_bt_lightgbm_na,
#      file = "attempt_2/results/tune_bt_lightgbm_na.rda")

#### LIGHT GBM 5 (No Imputation) ######################################

bt_spec_na2 <-
  boost_tree(
    min_n = tune(),
    mtry = tune(),
    learn_rate = tune(),
    trees = tune(),
    tree_depth = tune(),
    stop_iter = 50
  ) |>
  set_engine("lightgbm", num_leaves = 48) |>
  set_mode("classification")

# define workflows ----

bt_wkflow_lightgbm_na2 <- workflow() |>
  add_model(bt_spec_na2) |>
  add_recipe(recipe_tree_lightgbm_na)

# hyperparameter tuning values ----

bt_params_na2 <- extract_parameter_set_dials(bt_wkflow_lightgbm_na2) |>
  update(
    mtry = mtry(c(50,200)),
    learn_rate = learn_rate(c(-3, -0.5)),
    trees = trees(c(750, 3250)),
    tree_depth = tree_depth(c(6,15))
  )

bt_grid_na2 <- grid_space_filling(bt_params_na2, size = 50)

# fit workflows/models ----
tic.clearlog() # clear log
tic("BT-lightgbm-na2") # start clock

tune_bt_lightgbm_na2 <- tune_race_anova(
  bt_wkflow_lightgbm_na2,
  resamples = airbnb_folds,
  grid = bt_grid_na2,
  metrics = metric_set(roc_auc),
  control = control_race(save_workflow = T)
)

toc(log = TRUE) # stop clock

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_lightgbm_na2 <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# # write out results (fitted/trained workflows) ----
save(tune_bt_lightgbm_na2, tictoc_bt_lightgbm_na2,
     file = "attempt_2/results/tune_bt_lightgbm_na2.rda")
