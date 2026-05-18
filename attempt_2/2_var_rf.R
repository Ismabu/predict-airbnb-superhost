# L03 Variable Selection ----
# Variable selection using random forest

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(future)
library(tictoc)
library(here)

# handle common conflicts
tidymodels_prefer()

# parallel processing ----
plan(multisession, workers = 15)

# create resamples/folds ----
load(here("attempt_2/data_vars/airbnb_split_folds.rda"))

set.seed(123)

rf_folds <- airbnb_train |> 
  vfold_cv(v = 5, repeats = 1, strata = price)


# basic recipe ----
recipe_basic <- recipe(price ~., data = airbnb_train) |> 
  step_rm(id) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = F) |> 
  step_mutate(across(contains("year"), as.character),
              has_reviews = factor(ifelse(number_of_reviews == 0, F, T))) |>
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_median(host_listings_count, host_total_listings_count,
                     bedrooms, beds, minimum_minimum_nights, 
                     maximum_minimum_nights, minimum_maximum_nights,
                     maximum_maximum_nights) |> 
  step_impute_mode(bathrooms_text, host_has_profile_pic, 
                   host_identity_verified, host_response_time) |> 
  step_impute_knn(starts_with("review"), host_response_rate,
                  host_acceptance_rate, host_neighbourhood) |> 
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_zv(all_predictors())

# check <- recipe_basic |> 
#   prep() |> 
#   bake(new_data = NULL)

# model specifications ----
rf_mod <- rand_forest(min_n = tune(), 
                      mtry = tune(),
                      trees = 1000) |> 
  set_mode("regression") |> 
  set_engine("ranger", importance = "impurity") 


# define workflows ----
rf_wflow <-
  workflow() |> 
  add_model(rf_mod) |> 
  add_recipe(recipe_basic)


# hyperparameter tuning values ----

rf_params <- extract_parameter_set_dials(rf_mod) |> 
  update(mtry = mtry(c(25,75)))

# build tuning grid
rf_grid <- grid_regular(rf_params, levels = 3)

# fit workflow/model ----
rf_tuned <- rf_wflow |> 
  tune_grid(
    resamples = rf_folds,
    grid = rf_grid,
    metrics = metric_set(mae),
    control = control_grid(save_workflow = T)
  )

# extract best model (optimal tuning parameters)

# autoplot(rf_tuned, metric = "mae")

optimal_wflow <- extract_workflow(rf_tuned) |> 
  finalize_workflow(select_best(rf_tuned, metric = "mae"))
# fit best model/results

var_select_fit_rf <- fit(optimal_wflow, airbnb_train)

# write out variable selection results ----
vip::vi(var_select_fit_rf)

imp_var_rf <- vip::vi(var_select_fit_rf) |> 
  arrange(desc(Importance)) |> 
  slice_head(n = 34) |> 
  pull(Variable)

save(imp_var_rf, file = here("attempt_2/data_vars/imp_var_rf.rda"))
