# L03 Variable Selection ----
# Setup preprocessing/recipes/feature engineering

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# load training data & variable selection results ----
load(here("attempt_1/data_vars/airbnb_split_folds.rda"))
load(here("attempt_1/data_vars/imp_var_lasso.rda"))

numeric_vars <- airbnb_train  |> 
  select(where(is.numeric)) |> 
  colnames()

factor_vars <- airbnb_train |> 
  select(where(is.factor), where(is.character),
         last_review, first_review, host_since) |> 
  colnames()

###############################################################################
# Recipe with variables selected by lasso
###############################################################################

## prep ----
imp_numeric_lasso <- imp_var_lasso[imp_var_lasso %in% numeric_vars]

n_level_lasso <- map_vec(
  factor_vars,
  \(x) str_starts(imp_var_lasso, pattern = x) |> 
    sum()
)

names(n_level_lasso) <- factor_vars

imp_factor_lasso <- enframe(n_level_lasso) |> 
  filter(value != 0) |> 
  pull(name)

var_keep_lasso <- c(imp_numeric_lasso, imp_factor_lasso)
var_rm_lasso <- setdiff(colnames(airbnb_train), 
                        c(var_keep_lasso, "host_is_superhost"))

## EDA ----

# ggplot(airbnb_train, aes(accommodates)) +
#   geom_histogram()
# 
# ggplot(airbnb_train, aes(bedrooms)) +
#   geom_histogram()
# 
# ggplot(airbnb_train, aes(calculated_host_listings_count_shared_rooms)) +
#       geom_histogram()

## Recipes -----
# linear recipe --

recipe_linear <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

# recipe_linear |>
#   prep() |>
#   bake(new_data = NULL)

save(recipe_linear, file = here("attempt_1/recipes/recipe_linear.rda"))

recipe_linear_yj <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  contains("calculated_host_listings"),
                  contains("nights"), host_listings_count, beds, 
                  number_of_reviews, reviews_per_month) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors()) 

# check <- recipe_linear_yj |>
#   prep() |>
#   bake(new_data = NULL)
# 
# ggplot(check, aes(accommodates)) + 
#   geom_histogram()
# 
# ggplot(check, aes(bedrooms)) + 
#   geom_histogram()

# ggplot(check, aes(calculated_host_listings_count_shared_rooms)) +
#   geom_histogram()

save(recipe_linear_yj, file = here("attempt_1/recipes/recipe_linear_yj.rda"))

# Tree recipe --

recipe_tree <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_zv(all_predictors())

# check <- recipe_tree |>
#   prep() |>
#   bake(new_data = NULL) #(184 columns)

save(recipe_tree, file = here("attempt_1/recipes/recipe_tree.rda"))

# mars recipe --

recipe_mars <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>  
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) 

save(recipe_mars, file = here("attempt_1/recipes/recipe_mars.rda"))

recipe_mars_yj <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  contains("calculated_host_listings"),
                  contains("nights"), host_listings_count, beds, 
                  number_of_reviews, reviews_per_month) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) 

save(recipe_mars_yj, file = here("attempt_1/recipes/recipe_mars_yj.rda"))

# Neural network recipe --

recipe_nn <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>  
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

save(recipe_nn, file = here("attempt_1/recipes/recipe_nn.rda"))

recipe_nn_yj <- recipe(host_is_superhost ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_date(host_since, first_review, last_review, features = "year",
            keep_original_cols = FALSE) |> 
  step_mutate(across(contains("year"), as.character)) |> 
  step_novel(all_nominal_predictors()) |>
  step_unknown(first_review_year, last_review_year, host_since_year, 
               new_level = "None") |> 
  step_string2factor(all_nominal_predictors()) |>
  step_impute_knn(starts_with("review"), beds, host_neighbourhood,
                  host_response_time, host_acceptance_rate) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |>  
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  contains("calculated_host_listings"),
                  contains("nights"), host_listings_count, beds, 
                  number_of_reviews, reviews_per_month) |>  
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors()) 

save(recipe_nn_yj, file = here("attempt_1/recipes/recipe_nn_yj.rda"))

