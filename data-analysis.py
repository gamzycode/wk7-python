# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set a Seaborn style for better looking plots
sns.set_style("whitegrid")

# --- Task 1: Load and Explore the Dataset ---

try:
    # Load the Iris dataset from scikit-learn
    iris_data = load_iris()

    # Create a Pandas DataFrame
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)

    # Add the target column with species names
    df['species'] = iris_data.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

    print("--- Task 1: Dataset Exploration ---")

    # Display the first few rows to inspect the data
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Check for missing values in each column
    print("\nMissing values in each column:")
    missing_values = df.isnull().sum()
    print(missing_values)

    # The Iris dataset is clean by default.
    # To demonstrate cleaning, we'll intentionally add a few missing values and then drop them.
    df_missing = df.copy()
    df_missing.loc[10:12, 'sepal length (cm)'] = np.nan
    df_missing.loc[15:16, 'petal width (cm)'] = np.nan
    
    print("\nMissing values after intentional corruption:")
    print(df_missing.isnull().sum())

    # Clean the dataset by dropping rows with any missing values
    df_cleaned = df_missing.dropna()
    print("\nMissing values after cleaning:")
    print(df_cleaned.isnull().sum())

except FileNotFoundError as e:
    print(f"Error: {e}. Please make sure the file is available.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")


# --- Task 2: Basic Data Analysis ---

print("\n\n--- Task 2: Basic Data Analysis ---")

# Compute the basic statistics for all numerical columns
print("\nStatistical summary of the dataset:")
print(df.describe())

# Perform groupings on the 'species' column to compute the mean
print("\nAverage measurements per species:")
species_means = df.groupby('species').mean(numeric_only=True)
print(species_means)

# Identify patterns and findings from the analysis
print("\n--- Findings from Analysis ---")
print("1. Setosa has the shortest sepal and petal lengths, while Virginica has the longest.")
print("2. Setosa species has the widest sepal, while the other two species have similar sepal widths.")


# --- Task 3: Data Visualization ---

print("\n\n--- Task 3: Data Visualization ---")

# Create a figure to hold all the plots
plt.style.use('seaborn-v0_8-deep')

# --- Line Chart (Simulated Time Series) ---
# The Iris dataset does not contain time data. This section simulates a time series
# to demonstrate the line chart as requested.
print("\nCreating Line Chart...")
df_time = df.copy()
df_time['date'] = pd.date_range(start='1/1/2023', periods=len(df_time))
plt.figure(figsize=(10, 6))
sns.lineplot(x='date', y='sepal length (cm)', data=df_time)
plt.title('Simulated Sepal Length Over Time')
plt.xlabel('Date')
plt.ylabel('Sepal Length (cm)')
plt.show()

# --- Bar Chart ---
print("\nCreating Bar Chart...")
plt.figure(figsize=(8, 6))
# Calculate the mean petal length for each species
avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
avg_petal_length.plot(kind='bar', color=['#6a0dad', '#007bff', '#17a2b8'])
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.xticks(rotation=0)
plt.show()

# --- Histogram ---
print("\nCreating Histogram...")
plt.figure(figsize=(8, 6))
sns.histplot(df['sepal width (cm)'], kde=True, bins=15, color='#28a745')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# --- Scatter Plot ---
print("\nCreating Scatter Plot...")
plt.figure(figsize=(10, 6))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, s=80, style='species')
plt.title('Sepal Length vs. Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()
