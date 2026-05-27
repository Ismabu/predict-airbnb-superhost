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

# # Lightgbm recipe 
# recipe_tree_lightgbm <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_unknown(first_review_year, last_review_year, host_since_year,
#                host_location, new_level = "None") |>
#   step_string2factor(all_nominal_predictors(),
#                      -c(amenities, host_about, description)) |>
#   step_impute_median(all_numeric_predictors(),
#                      -c(starts_with("review"), host_response_rate,
#                         host_acceptance_rate)) |>
#   step_impute_mode(all_nominal_predictors(),
#                    -c(host_neighbourhood, amenities, host_about,
#                       description)) |>
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood,
#                   impute_with =
#                     imp_vars(all_predictors(),
#                              -c(amenities, host_about, description))) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 125) |>
#   step_tokenfilter(host_about, max_tokens = 75) |>
#   step_tfidf(amenities, host_about, description, sparse = "no") |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm,
#      file = "attempt_2/recipes/recipe_tree_lightgbm.rda")
# 
# # Lightgbm recipe 2
#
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

# # Lightgbm recipe 3 (increased comp time 5x for small improvement)
#
# recipe_tree_lightgbm_nn <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_unknown(first_review_year, last_review_year, host_since_year,
#                host_location, new_level = "None") |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "no") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_impute_median(all_numeric_predictors(),
#                      -c(starts_with("review"), host_response_rate,
#                         host_acceptance_rate)) |>
#   step_impute_mode(all_nominal_predictors(), -host_neighbourhood) |>
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood) |>
#   step_zv(all_predictors())

# save(recipe_tree_lightgbm_nn,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_nn.rda")

# Lightgbm recipe 4

# recipe_tree_lightgbm_na <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_na,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_na.rda")

# Lightgbm recipe 5

# recipe_tree_lightgbm_tf <- recipe(host_is_superhost ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors(),
#                      -c(amenities, host_about, description)) |>
#   step_impute_median(all_numeric_predictors(), 
#                      -c(starts_with("review"), host_response_rate,
#                         host_acceptance_rate)) |> 
#   step_impute_mode(all_nominal_predictors(), 
#                    -c(host_neighbourhood, amenities, host_about, 
#                       description)) |> 
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood,
#                   impute_with = 
#                     imp_vars(all_predictors(),
#                              -c(amenities, host_about, description))) |> 
#   step_tokenize(amenities, host_about, description) |> 
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tf(amenities, host_about, description, sparse = "no") |> 
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_tf, 
#      file = "attempt_2/recipes/recipe_tree_lightgbm_tf.rda")

# Lightgbm recipe 6

# recipe_tree_lightgbm_geo <- recipe(host_is_superhost ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character),
#               center_lat = case_when(
#                 listing_location == "chicago" ~ 41.8839,
#                 listing_location == "jersey city" ~ 40.7175,
#                 listing_location == "washington dc" ~ 38.8951,
#                 .default = NULL
#               ),
#               center_lon = case_when(
#                 listing_location == "chicago" ~ -87.6316,
#                 listing_location == "jersey city" ~ -74.0370,
#                 listing_location == "washington dc" ~  -77.0364,
#                 .default = NULL
#               ),
#               geo_dist = geosphere::distHaversine(
#                 matrix(c(longitude, latitude), ncol = 2),
#                 matrix(c(center_lon, center_lat), ncol = 2))
#               ) |>
#   step_rm(center_lat, center_lon) |>
#   step_kmeans(latitude, longitude, k = 10) |> 
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors(),
#                      -c(amenities, host_about, description)) |>
#   step_impute_median(all_numeric_predictors(), 
#                      -c(starts_with("review"), host_response_rate,
#                         host_acceptance_rate)) |> 
#   step_impute_mode(all_nominal_predictors(), 
#                    -c(host_neighbourhood, amenities, host_about, 
#                       description)) |> 
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood,
#                   impute_with = 
#                     imp_vars(all_predictors(),
#                              -c(amenities, host_about, description))) |> 
#   step_tokenize(amenities, host_about, description) |> 
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "no") |> 
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_geo, 
#      file = "attempt_2/recipes/recipe_tree_lightgbm_geo.rda")

# Lightgbm recipe 7
# 
# recipe_tree_lightgbm_ratio <- recipe(host_is_superhost ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character),
#               baths_per_accom = bathrooms / accommodates,
#               beds_per_accom = beds / accommodates,
#               amenity_density = num_amenities / accommodates) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors(),
#                      -c(amenities, host_about, description)) |>
#   step_impute_median(all_numeric_predictors(), 
#                      -c(starts_with("review"), host_response_rate,
#                         host_acceptance_rate)) |> 
#   step_impute_mode(all_nominal_predictors(), 
#                    -c(host_neighbourhood, amenities, host_about, 
#                       description)) |> 
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood,
#                   impute_with = 
#                     imp_vars(all_predictors(),
#                              -c(amenities, host_about, description))) |> 
#   step_tokenize(amenities, host_about, description) |> 
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "no") |> 
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_ratio, 
#      file = "attempt_2/recipes/recipe_tree_lightgbm_ratio.rda")
# 
# # Lightgbm recipe 8
# 
# recipe_tree_lightgbm_all <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_tokenize(amenities, host_about, description) |> 
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_novel(all_nominal_predictors()) |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_lencode_glm(neighbourhood_cleansed, property_type, 
#                    outcome = vars(host_is_superhost)) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_all,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_all.rda")
# 
# # lightgbm recipe 9
# 
# recipe_tree_lightgbm_oa <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id, host_about, description) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(), -amenities) |>
#   step_tokenize(amenities) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tfidf(amenities, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_oa,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_oa.rda")
# 
# # XGboost recipe 1
# 
# recipe_tree_xg_na <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_unknown(all_nominal_predictors(), new_level = "Missing") |>
#   step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_xg_na,
#      file = "attempt_2/recipes/recipe_tree_xg_na.rda")
# 
# # Lightgbm recipe 10
# 
# recipe_tree_lightgbm_geo2 <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character),
#               center_lat = case_when(
#                 listing_location == "chicago" ~ 41.8839,
#                 listing_location == "jersey city" ~ 40.7175,
#                 listing_location == "washington dc" ~ 38.8951,
#                 .default = NULL
#               ),
#               center_lon = case_when(
#                 listing_location == "chicago" ~ -87.6316,
#                 listing_location == "jersey city" ~ -74.0370,
#                 listing_location == "washington dc" ~  -77.0364,
#                 .default = NULL
#               ),
#               geo_dist = geosphere::distHaversine(
#                 matrix(c(longitude, latitude), ncol = 2),
#                 matrix(c(center_lon, center_lat), ncol = 2))
#   ) |>
#   step_rm(center_lat, center_lon) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_geo2, 
#      file = "attempt_2/recipes/recipe_tree_lightgbm_geo2.rda")
# 
# # lightgbm recipe 11
# 
# recipe_tree_lightgbm_oa2 <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id, host_about, description) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(), -amenities) |>
#   step_tokenize(amenities) |>
#   step_tokenfilter(amenities, max_tokens = 400) |>
#   step_tfidf(amenities, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_oa2,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_oa2.rda")
# 
# # Lightgbm recipe 12
# 
# recipe_tree_lightgbm_cor <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors()) |> 
#   step_corr(all_predictors()) 
# 
# save(recipe_tree_lightgbm_cor,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_cor.rda")
# 
# # Lightgbm recipe 13
# 
# recipe_tree_lightgbm_len <- recipe(host_is_superhost ~., data = airbnb_train) |>
#   step_rm(id) |>
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |>
#   step_mutate(across(contains("year"), as.character)) |>
#   step_novel(all_nominal_predictors(),
#              -c(amenities, host_about, description)) |>
#   step_tokenize(amenities, host_about, description) |>
#   step_stopwords(description, host_about) |>
#   step_tokenfilter(amenities, max_tokens = 200) |>
#   step_tokenfilter(description, max_tokens = 75) |>
#   step_tokenfilter(host_about, max_tokens = 50 ) |>
#   step_tfidf(amenities, host_about, description, sparse = "yes") |>
#   step_string2factor(all_nominal_predictors()) |>
#   step_lencode_mixed(host_neighbourhood, neighbourhood_cleansed,
#                    property_type,  room_type, host_location, 
#                    listing_location,
#                    outcome = vars(host_is_superhost)) |>
#   step_integer(all_nominal_predictors()) |>
#   step_zv(all_predictors())
# 
# save(recipe_tree_lightgbm_len,
#      file = "attempt_2/recipes/recipe_tree_lightgbm_len.rda")
