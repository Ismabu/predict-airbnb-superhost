# L03 Variable Selection ----
# Variable selection using lasso regression

# load package(s) ----
library(tidyverse)
library(tidymodels)
library(tictoc)
library(future)
library(here)

# handle common conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession, workers = 15)

# create resamples/folds ----
load(here("attempt_1/data_vars/airbnb_split_folds.rda"))

set.seed(123)

lasso_folds <- airbnb_train |> 
  vfold_cv(v = 5, repeats = 1, strata = host_is_superhost)
# basic recipe ----

recipe_basic <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(id) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_median(host_listings_count, host_total_listings_count,
                     bedrooms, contains("nights"),  bathrooms) |> 
  step_impute_mode(host_has_profile_pic, host_identity_verified) |> 
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_response_rate,
                  host_acceptance_rate) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_normalize(all_predictors())

#tmp <- prep(recipe_basic) |> bake(new_data = NULL)

# model specifications ----
lasso_mod <- logistic_reg(
  mixture = 1,
  penalty = tune()
) |> 
  set_mode("classification") |> 
  set_engine("glmnet") 
  

# define workflows ----
lasso_wflow <-
  workflow() |> 
  add_model(lasso_mod) |> 
  add_recipe(recipe_basic)


# hyperparameter tuning values ----

lasso_params <- extract_parameter_set_dials(lasso_mod) |> 
  update(penalty = penalty(c(-5,-0.2)))

# build tuning grid
lasso_grid <- grid_regular(lasso_params, levels = 5)

# fit workflow/model ----
lasso_tuned <- lasso_wflow |> 
  tune_grid(
    resamples = lasso_folds,
    grid = lasso_grid,
    metrics = metric_set(roc_auc),
    control = control_grid(save_workflow = T)
  )
  
# extract best model (optimal tuning parameters)
# autoplot(lasso_tuned, metric = "roc_auc")
# show_best(lasso_tuned, metric = "roc_auc")
# select_best(lasso_tuned, metric = "roc_auc")

optimal_wflow <- extract_workflow(lasso_tuned) |> 
  finalize_workflow(select_best(lasso_tuned, metric = "roc_auc"))
# fit best model/results

var_select_fit_lasso <- fit(optimal_wflow, airbnb_train)

# write out variable selection results ----
imp_var_lasso <- var_select_fit_lasso |> 
  tidy() |> 
  filter(estimate != 0) |> 
  pull(term)

save(imp_var_lasso, file = here("attempt_1/data_vars/imp_var_lasso.rda"))
