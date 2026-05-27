# Define and fit ...

# load packages ----
library(tidyverse)
library(tidymodels)
library(lightgbm)
library(xgboost)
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

# load("attempt_2/recipes/recipe_tree_lightgbm.rda")
load("attempt_2/recipes/recipe_tree_lightgbm_tt.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_nn.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_na.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_tf.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_geo.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_ratio.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_all.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_oa.rda")
# load("attempt_2/recipes/recipe_tree_xg_na.rda")
# load("attempt_2/recipes/recipe_tree_cb_na.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_geo2.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_oa2.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_cor.rda")
# load("attempt_2/recipes/recipe_tree_lightgbm_len.rda")




# set up parallel processing
plan(multisession, workers = 10)

# model specifications ----
# bt_spec <- 
#   boost_tree( 
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune()
#   ) |> 
#   set_engine("lightgbm") |> 
#   set_mode("regression")

# define workflows ----

# bt_wkflow_lightgbm <- workflow() |> 
#   add_model(bt_spec) |> 
#   add_recipe(recipe_tree_lightgbm)
# 
# # hyperparameter tuning values ----
# 
# bt_params <- extract_parameter_set_dials(bt_wkflow_lightgbm) |> 
#   update(
#     mtry = mtry(c(5,100)), 
#     learn_rate = learn_rate(c(-5, -0.2)),
#     trees = trees(c(500, 1500)),
#     tree_depth = tree_depth(c(4,9))
#   )
# 
# bt_grid <- grid_space_filling(bt_params, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm") # start clock
# 
# tune_bt_lightgbm <- tune_race_anova(
#   bt_wkflow_lightgbm, 
#   resamples = airbnb_folds,
#   grid = bt_grid,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm, tictoc_bt_lightgbm, 
#      file = "attempt_2/results/tune_bt_lightgbm.rda")

#### LIGHT GBM 2 (TOKENS TUNING) ##########################################

# define workflows ----

bt_wkflow_lightgbm_tt <- workflow() |>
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
  metrics = metric_set(mae),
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


#### LIGHT GBM 3 (Better imputation) ######################################

# # define workflows ----
# 
# bt_wkflow_lightgbm_nn <- workflow() |>
#   add_model(bt_spec) |>
#   add_recipe(recipe_tree_lightgbm_nn)
# 
# # hyperparameter tuning values ----
# 
# bt_params_nn <- extract_parameter_set_dials(bt_wkflow_lightgbm_nn) |> 
#   update(
#     mtry = mtry(c(5,100)), 
#     learn_rate = learn_rate(c(-5, -0.2)),
#     trees = trees(c(500, 1500)),
#     tree_depth = tree_depth(c(4,9))
#   )
# 
# bt_grid <- grid_space_filling(bt_params_nn, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-nn") # start clock
# 
# tune_bt_lightgbm_nn <- tune_race_anova(
#   bt_wkflow_lightgbm_nn, 
#   resamples = airbnb_folds,
#   grid = bt_grid,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_nn <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_nn, tictoc_bt_lightgbm_nn, 
#      file = "attempt_2/results/tune_bt_lightgbm_nn.rda")

#### LIGHT GBM 4 (New Ranges) ######################################

# # model specifications ----
# bt_spec_wide <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune()) |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_wide <- workflow() |>
#   add_model(bt_spec_wide) |>
#   add_recipe(recipe_tree_lightgbm)
# 
# # hyperparameter tuning values ----
# 
# bt_params_wide <- extract_parameter_set_dials(bt_wkflow_lightgbm_wide) |>
#   update(
#     mtry = mtry(c(5,300)),
#     learn_rate = learn_rate(c(-5, -0.5)),
#     trees = trees(c(500, 4000)),
#     tree_depth = tree_depth(c(4,12))
#   )
# 
# bt_grid_wide <- grid_space_filling(bt_params_wide, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-wide") # start clock
# 
# tune_bt_lightgbm_wide <- tune_race_anova(
#   bt_wkflow_lightgbm_wide,
#   resamples = airbnb_folds,
#   grid = bt_grid_wide,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_wide <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_wide, tictoc_bt_lightgbm_wide,
#      file = "attempt_2/results/tune_bt_lightgbm_wide.rda")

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
#   set_engine("lightgbm", num_leaves = 58) |>
#   set_mode("regression")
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
#     tree_depth = tree_depth(c(6,10))
#   )
# 
# bt_grid_na <- grid_space_filling(bt_params_na, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-na") # start clock
# 
# tune_bt_lightgbm_na <- tune_grid(
#   bt_wkflow_lightgbm_na,
#   resamples = airbnb_folds,
#   grid = bt_grid_na,
#   metrics = metric_set(mae),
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

#### LIGHT GBM 6 (TF) #####################################################

# define workflows ----
# 
# bt_wkflow_lightgbm_tf <- workflow() |>
#   add_model(bt_spec_wide) |>
#   add_recipe(recipe_tree_lightgbm_tf)
# 
# # hyperparameter tuning values ----
# 
# bt_params_tf <- extract_parameter_set_dials(bt_wkflow_lightgbm_tf) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-5, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,10)),
#     num_leaves = num_leaves(c(10, 75))
#   )
# 
# bt_grid_tf <- grid_space_filling(bt_params_tf, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-tf") # start clock
# 
# tune_bt_lightgbm_tf <- tune_race_anova(
#   bt_wkflow_lightgbm_tf,
#   resamples = airbnb_folds,
#   grid = bt_grid_tf,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_tf <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_tf, tictoc_bt_lightgbm_tf,
#      file = "attempt_2/results/tune_bt_lightgbm_tf.rda")
# 
# #### LIGHT GBM 7 (GEO Features) ########################################
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_geo <- workflow() |>
#   add_model(bt_spec_wide) |>
#   add_recipe(recipe_tree_lightgbm_geo)
# 
# # hyperparameter tuning values ----
# 
# bt_params_geo <- extract_parameter_set_dials(bt_wkflow_lightgbm_geo) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-5, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,10)),
#     num_leaves = num_leaves(c(10, 75))
#   )
# 
# bt_grid_geo <- grid_space_filling(bt_params_geo, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-geo") # start clock
# 
# tune_bt_lightgbm_geo <- tune_race_anova(
#   bt_wkflow_lightgbm_geo,
#   resamples = airbnb_folds,
#   grid = bt_grid_geo,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_geo <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_geo, tictoc_bt_lightgbm_geo,
#      file = "attempt_2/results/tune_bt_lightgbm_geo.rda")

#### LIGHT GBM 8 (RATIO Features) ########################################

# define workflows ----
# 
# bt_wkflow_lightgbm_ratio <- workflow() |>
#   add_model(bt_spec_wide) |>
#   add_recipe(recipe_tree_lightgbm_ratio)
# 
# # hyperparameter tuning values ----
# 
# bt_params_ratio <- extract_parameter_set_dials(bt_wkflow_lightgbm_ratio) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-5, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,10)),
#     num_leaves = num_leaves(c(10, 75))
#   )
# 
# bt_grid_ratio <- grid_space_filling(bt_params_ratio, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-ratio") # start clock
# 
# tune_bt_lightgbm_ratio <- tune_race_anova(
#   bt_wkflow_lightgbm_ratio,
#   resamples = airbnb_folds,
#   grid = bt_grid_ratio,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_ratio <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_ratio, tictoc_bt_lightgbm_ratio,
#      file = "attempt_2/results/tune_bt_lightgbm_ratio.rda")

#### LIGHT GBM 9 (COMBINED) ######################################
# 
# bt_spec_all <-
#   boost_tree(
#     trees = tune(),
#     tree_depth = tune(),
#     min_n = tune(),
#     learn_rate = tune(),
#     loss_reduction = tune(),
#     sample_size = tune(),
#     mtry = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune()) |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_all <- workflow() |>
#   add_model(bt_spec_all) |>
#   add_recipe(recipe_tree_lightgbm_all)
# 
# # hyperparameter tuning values ----
# 
# bt_params_all <- extract_parameter_set_dials(bt_wkflow_lightgbm_all) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 5000)),
#     tree_depth = tree_depth(c(6,12)),
#     loss_reduction = loss_reduction(c(-5, 1)),
#     sample_size = sample_prop(c(0.6, 1.0)),
#     num_leaves = num_leaves(c(31, 255))
#   )
# 
# bt_grid_all <- grid_space_filling(bt_params_all, size = 60)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-all") # start clock
# 
# tune_bt_lightgbm_all <- tune_race_anova(
#   bt_wkflow_lightgbm_all,
#   resamples = airbnb_folds,
#   grid = bt_grid_all,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_all <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_all, tictoc_bt_lightgbm_all,
#      file = "attempt_2/results/tune_bt_lightgbm_all.rda")

# #### XGBoost 1  (No Imputation) #########################################
# 
# bt_spec_na <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("xgboost") |>
#   set_mode("regression")
#
# # define workflows ----
#
# bt_wkflow_xg_na <- workflow() |>
#   add_model(bt_spec_na) |>
#   add_recipe(recipe_tree_xg_na)
#
# # hyperparameter tuning values ----
#
# bt_params_na <- extract_parameter_set_dials(bt_wkflow_xg_na) |>
#   update(
#     mtry = mtry(c(50,350)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3500)),
#     tree_depth = tree_depth(c(5,12))
#   )
#
# bt_grid_na <- grid_space_filling(bt_params_na, size = 50)
#
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-xg-na") # start clock
#
# tune_bt_xg_na <- tune_race_anova(
#   bt_wkflow_xg_na,
#   resamples = airbnb_folds,
#   grid = bt_grid_na,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
#
# toc(log = TRUE) # stop clock
#
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
#
# tictoc_bt_xg_na <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
#
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_xg_na, tictoc_bt_xg_na,
#      file = "attempt_2/results/tune_bt_xg_na.rda")
#

#### LIGHT GBM 10 (Only Amenities) ######################################

# bt_spec_oa <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune(), loss_function = "MAE") |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_oa <- workflow() |>
#   add_model(bt_spec_oa) |>
#   add_recipe(recipe_tree_lightgbm_oa)
# 
# # hyperparameter tuning values ----
# 
# bt_params_oa <- extract_parameter_set_dials(bt_wkflow_lightgbm_oa) |>
#   update(
#     mtry = mtry(c(50,150)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3500)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_oa <- grid_space_filling(bt_params_oa, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-oa") # start clock
# 
# tune_bt_lightgbm_oa <- tune_race_anova(
#   bt_wkflow_lightgbm_oa,
#   resamples = airbnb_folds,
#   grid = bt_grid_oa,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_oa <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_oa, tictoc_bt_lightgbm_oa,
#      file = "attempt_2/results/tune_bt_lightgbm_oa.rda")

#### LIGHT GBM 11 (No Imputation 2) ######################################
# 
# bt_spec_na2 <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = 58) |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_na2 <- workflow() |>
#   add_model(bt_spec_na2) |>
#   add_recipe(recipe_tree_lightgbm_na)
# 
# # hyperparameter tuning values ----
# 
# bt_params_na2 <- extract_parameter_set_dials(bt_wkflow_lightgbm_na2) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,10))
#     )
# 
# bt_grid_na2 <- grid_space_filling(bt_params_na2, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-na2") # start clock
# 
# tune_bt_lightgbm_na2 <- tune_race_anova(
#   bt_wkflow_lightgbm_na2,
#   resamples = airbnb_folds,
#   grid = bt_grid_na2,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_na2 <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_na2, tictoc_bt_lightgbm_na2,
#      file = "attempt_2/results/tune_bt_lightgbm_na2.rda")
# 

#### LIGHT GBM 12 (Geo 2) ######################################

# bt_spec_geo2 <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune(), objective = "mae") |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_geo2 <- workflow() |>
#   add_model(bt_spec_geo2) |>
#   add_recipe(recipe_tree_lightgbm_geo2)
# 
# # hyperparameter tuning values ----
# 
# bt_params_geo2 <- extract_parameter_set_dials(bt_wkflow_lightgbm_geo2) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_geo2 <- grid_space_filling(bt_params_geo2, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-geo2") # start clock
# 
# tune_bt_lightgbm_geo2 <- tune_race_anova(
#   bt_wkflow_lightgbm_geo2,
#   resamples = airbnb_folds,
#   grid = bt_grid_geo2,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_geo2 <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_geo2, tictoc_bt_lightgbm_geo2,
#      file = "attempt_2/results/tune_bt_lightgbm_geo2.rda")

#### LIGHT GBM 13 (OA 2) ######################################

# bt_spec_oa2 <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune(), objective = "mae") |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_oa2 <- workflow() |>
#   add_model(bt_spec_oa2) |>
#   add_recipe(recipe_tree_lightgbm_oa2)
# 
# # hyperparameter tuning values ----
# 
# bt_params_oa2 <- extract_parameter_set_dials(bt_wkflow_lightgbm_oa2) |>
#   update(
#     mtry = mtry(c(50,300)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_oa2 <- grid_space_filling(bt_params_oa2, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-oa2") # start clock
# 
# tune_bt_lightgbm_oa2 <- tune_race_anova(
#   bt_wkflow_lightgbm_oa2,
#   resamples = airbnb_folds,
#   grid = bt_grid_oa2,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_oa2 <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_oa2, tictoc_bt_lightgbm_oa2,
#      file = "attempt_2/results/tune_bt_lightgbm_oa2.rda")

#### LIGHT GBM 14 (corr) ######################################
# 
# bt_spec_cor <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune(), objective = "mae") |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_cor <- workflow() |>
#   add_model(bt_spec_cor) |>
#   add_recipe(recipe_tree_lightgbm_cor)
# 
# # hyperparameter tuning values ----
# 
# bt_params_cor <- extract_parameter_set_dials(bt_wkflow_lightgbm_cor) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_cor <- grid_space_filling(bt_params_cor, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-cor") # start clock
# 
# tune_bt_lightgbm_cor <- tune_race_anova(
#   bt_wkflow_lightgbm_cor,
#   resamples = airbnb_folds,
#   grid = bt_grid_cor,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_cor <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_cor, tictoc_bt_lightgbm_cor,
#      file = "attempt_2/results/tune_bt_lightgbm_cor.rda")

#### LIGHT GBM 15 (lencode) ######################################
# 
# bt_spec_len <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune(), objective = "mae") |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_len <- workflow() |>
#   add_model(bt_spec_len) |>
#   add_recipe(recipe_tree_lightgbm_len)
# 
# # hyperparameter tuning values ----
# 
# bt_params_len <- extract_parameter_set_dials(bt_wkflow_lightgbm_len) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_len <- grid_space_filling(bt_params_len, size = 50)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-len") # start clock
# 
# tune_bt_lightgbm_len <- tune_race_anova(
#   bt_wkflow_lightgbm_len,
#   resamples = airbnb_folds,
#   grid = bt_grid_len,
#   metrics = metric_set(mae),
#   control = control_race(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_len <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_len, tictoc_bt_lightgbm_len,
#      file = "attempt_2/results/tune_bt_lightgbm_len.rda")

#### LIGHT GBM 15 (lencode final) ######################################
# 
# bt_spec_len2 <-
#   boost_tree(
#     min_n = tune(),
#     mtry = tune(),
#     learn_rate = tune(),
#     trees = tune(),
#     tree_depth = tune(),
#     stop_iter = 50
#   ) |>
#   set_engine("lightgbm", num_leaves = tune()) |>
#   set_mode("regression")
# 
# # define workflows ----
# 
# bt_wkflow_lightgbm_len2 <- workflow() |>
#   add_model(bt_spec_len2) |>
#   add_recipe(recipe_tree_lightgbm_len2)
# 
# # hyperparameter tuning values ----
# 
# bt_params_len2 <- extract_parameter_set_dials(bt_wkflow_lightgbm_len2) |>
#   update(
#     mtry = mtry(c(50,200)),
#     learn_rate = learn_rate(c(-3, -0.5)),
#     trees = trees(c(750, 3250)),
#     tree_depth = tree_depth(c(6,12))
#   )
# 
# bt_grid_len2 <- grid_space_filling(bt_params_len2, size = 40)
# 
# # fit workflows/models ----
# tic.clearlog() # clear log
# tic("BT-lightgbm-len2") # start clock
# 
# tune_bt_lightgbm_len2 <- tune_grid(
#   bt_wkflow_lightgbm_len2,
#   resamples = airbnb_folds,
#   grid = bt_grid_len2,
#   metrics = metric_set(mae),
#   control = control_grid(save_workflow = T)
# )
# 
# toc(log = TRUE) # stop clock
# 
# # Extract runtime info
# time_log <- tic.log(format = FALSE)
# 
# tictoc_bt_lightgbm_len2 <- tibble(
#   model = time_log[[1]]$msg,
#   start_time = time_log[[1]]$tic,
#   end_time = time_log[[1]]$toc,
#   runtime = end_time - start_time
# )
# 
# # # write out results (fitted/trained workflows) ----
# save(tune_bt_lightgbm_len2, tictoc_bt_lightgbm_len2,
#      file = "attempt_2/results/tune_bt_lightgbm_len2.rda")
# 
