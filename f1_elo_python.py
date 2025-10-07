import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Constants
INITIAL_ELO = 2000
K_FACTOR = 32  # Standard K-factor for Elo adjustments

# Car Rating Calculation
def calculate_car_rating(t_driver, t_fastest):
    return ((t_driver - t_fastest) / t_fastest)*198

# Elo Rating Adjustment
def elo_adjustment(rating_a, rating_b, outcome, k_factor=K_FACTOR):
    expected_a = 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    new_rating_a = rating_a + k_factor * (outcome - expected_a)
    return new_rating_a

# Load Race Results from File
def load_race_results(filename):
    df = pd.read_csv(filename, delimiter=",", skipinitialspace=True)
    df.columns = df.columns.str.strip()  # Remove any extra spaces
    return df

# Load Car Ratings from File
def load_car_ratings(filename):
    df = pd.read_csv(filename, delimiter=",", skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df

# Load Qualifying Lap Times from File
def load_qualifying_times(filename):
    df = pd.read_csv(filename, delimiter=",", skipinitialspace=True)

    print("Columns in qualifying_times.csv before cleaning:", df.columns)  # Debugging step
    df.columns = df.columns.str.strip()  # Remove any extra spaces
    print("Columns after cleaning:", df.columns)  # Check cleaned names

    # Ensure LapTime column exists
    if "Lap Time" in df.columns:
        df.rename(columns={"Lap Time": "LapTime"}, inplace=True)
    
    if "LapTime" not in df.columns:
        raise KeyError("LapTime column is missing from qualifying_times.csv. Check CSV formatting.")

    return df

# Process Race Results and Update Elo
def process_race_results(race_results_file, car_ratings_file, qualifying_times_file):
    race_results_df = load_race_results(race_results_file)
    car_ratings_df = load_car_ratings(car_ratings_file)
    qualifying_times_df = load_qualifying_times(qualifying_times_file)
    
    driver_elo = {}
    elo_history = {}
    
    for _, race_data in race_results_df.groupby(["Race", "Year"]):
        race_name = f"{race_data.iloc[0]['Race']} {race_data.iloc[0]['Year']}"
        drivers = race_data["Driver"].tolist()
        
        for driver in drivers:
            if driver not in driver_elo:
                driver_elo[driver] = INITIAL_ELO
                elo_history[driver] = [("Start", INITIAL_ELO)]
        
        for i, driver_a in enumerate(drivers):
            for j, driver_b in enumerate(drivers):
                if i < j:
                    driver_elo[driver_a] = elo_adjustment(driver_elo[driver_a], driver_elo[driver_b], 1)
                    driver_elo[driver_b] = elo_adjustment(driver_elo[driver_b], driver_elo[driver_a], 0)
        
        for driver in drivers:
            elo_history[driver].append((race_name, driver_elo[driver]))
    
    qualifying_times_df["CarRating"] = qualifying_times_df.apply(lambda row: calculate_car_rating(row["LapTime"], qualifying_times_df[(qualifying_times_df["Race"] == row["Race"]) & (qualifying_times_df["Year"] == row["Year"])]["LapTime"].min()), axis=1)
    
    return driver_elo, qualifying_times_df, elo_history

# Plot Elo Ratings Over Time
def plot_elo_history(elo_history):
    plt.figure(figsize=(12, 6))
    for driver, history in elo_history.items():
        races, ratings = zip(*history)
        plt.plot(races, ratings, marker='o', label=driver)
    
    plt.xlabel("Race (Year)")
    plt.ylabel("Elo Rating")
    plt.title("Elo Rating Progression Over Time")
    plt.xticks(rotation=45, ha='right')
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.grid()
    plt.show()

# Example Usage
race_results_file = "race_results.csv"
car_ratings_file = "car_ratings.csv"
qualifying_times_file = "qualifying_times.csv"

driver_elo, qualifying_times, elo_history = process_race_results(race_results_file, car_ratings_file, qualifying_times_file)
print("Updated Elo Ratings:", driver_elo)
print("Updated Car Ratings:", qualifying_times[["Race", "Year", "Driver", "CarRating"]])

plot_elo_history(elo_history)
