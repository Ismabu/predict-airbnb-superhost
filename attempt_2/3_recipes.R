# L03 Variable Selection ----
# Setup preprocessing/recipes/feature engineering

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(textrecipes)
library(MachineShop)
library(embed)
set.seed(123)
# handle common conflicts
tidymodels_prefer()

# load training data & variable selection results ----
load("attempt_2/data_vars/airbnb_split_folds.rda")

# Lightgbm recipe TT
recipe_tree_lightgbm_tt <- recipe(host_is_superhost ~., data = airbnb_train) |>
  step_rm(id) |>
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = F) |>
  step_mutate(across(contains("year"), as.character)) |>
  step_novel(all_nominal_predictors(),
             -c(amenities, host_about, description)) |>
  step_tokenize(amenities, host_about, description) |>
  step_stopwords(description, host_about) |>
  step_tokenfilter(amenities,
                   max_tokens = tune(id = "amenities_tokens")) |>
  step_tokenfilter(description,
                   max_tokens = tune(id = "description_tokens")) |>
  step_tokenfilter(host_about,
                   max_tokens = tune(id = "host_about_tokens")) |>
  step_tfidf(amenities, host_about, description, sparse = "yes") |>
  step_string2factor(all_nominal_predictors()) |>
  step_integer(all_nominal_predictors()) |>
  step_zv(all_predictors())

save(recipe_tree_lightgbm_tt,
     file = "attempt_2/recipes/recipe_tree_lightgbm_tt.rda")

# Lightgbm recipe NA
recipe_tree_lightgbm_na <- recipe(host_is_superhost ~., data = airbnb_train) |>
  step_rm(id) |>
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = F) |>
  step_mutate(across(contains("year"), as.character)) |>
  step_novel(all_nominal_predictors(),
             -c(amenities, host_about, description)) |>
  step_tokenize(amenities, host_about, description) |>
  step_stopwords(description, host_about) |>
  step_tokenfilter(amenities, max_tokens = 60) |>
  step_tokenfilter(description, max_tokens = 100) |>
  step_tokenfilter(host_about, max_tokens = 115) |>
  step_tfidf(amenities, host_about, description, sparse = "yes") |>
  step_string2factor(all_nominal_predictors()) |>
  step_integer(all_nominal_predictors()) |>
  step_zv(all_predictors())

save(recipe_tree_lightgbm_na,
     file = "attempt_2/recipes/recipe_tree_lightgbm_na.rda")
