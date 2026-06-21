#Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset

print("\nLoading Dataset")
df = pd.read_csv(r"C:\Users\supra\Documents\Data_Science_Tasks(THIRANEX)\Spotify_EDA_Project\dataset\spotify-tracks-dataset-detailed.csv")
print("Dataset Loaded Successfully!")

# Basic Information
print("\nDataset Overview")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

# Statistical Summary

print("\nStatistical Summary")
print(df.describe())

# Missing Values Check

print("\nMissing Values")
print(df.isnull().sum())

# Duplicate Values Check

print("\nDuplicate Records")
print("Duplicate Rows:", df.duplicated().sum())

# Popularity Distribution

print("\nPopularity Distribution")
plt.figure(figsize=(8,5))
sns.histplot(df['popularity'], bins=30, kde=True)
plt.title("Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Count")
plt.show()


# Danceability Distribution

print("\nDanceability Distribution")
plt.figure(figsize=(8,5))
sns.histplot(df['danceability'], bins=30, kde=True)
plt.title("Danceability Distribution")
plt.xlabel("Danceability")
plt.ylabel("Count")
plt.show()

# Energy Distribution

print("\nEnergy Distribution")
plt.figure(figsize=(8,5))
sns.histplot(df['energy'], bins=30, kde=True)
plt.title("Energy Distribution")
plt.xlabel("Energy")
plt.ylabel("Count")
plt.show()

# Correlation Heatmap

print("\nCorrelation Analysis")
numeric_df = df.select_dtypes(include='number')
plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(),cmap='coolwarm',annot=True, fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

# Top 10 Genres by Popularity

print("\nTop 10 Genres by Average Popularity")
top_genres = (df.groupby('track_genre')['popularity'].mean().sort_values(ascending=False).head(10))
plt.figure(figsize=(10,5))
sns.barplot(x=top_genres.values,y=top_genres.index, palette='viridis')
plt.title("Top 10 Genres by Average Popularity")
plt.xlabel("Average Popularity")
plt.ylabel("Genre")
plt.show()

# Danceability vs Popularity
print("\nDanceability vs Popularity")
plt.figure(figsize=(8,5))
sns.scatterplot(x='danceability',y='popularity',data=df)
plt.title("Danceability vs Popularity")
plt.show()

# Energy vs Popularity
print("\nEnergy vs Popularity")
plt.figure(figsize=(8,5))
sns.scatterplot(x='energy',y='popularity',data=df)
plt.title("Energy vs Popularity")
plt.show()

# Explicit Songs Analysis
print("\nExplicit Songs Analysis")
plt.figure(figsize=(8,5))
sns.boxplot(x='explicit',y='popularity',data=df)
plt.title("Explicit Songs vs Popularity")
plt.show()

# Insights
print("\nKEY INSIGHTS")
print("""1. Examined the popularity distribution of Spotify songs.
2. Analyzed danceability and energy characteristics.
3. Identified correlations between audio features.
4. Compared popularity across music genres.
5. Explored relationships between:
   - Danceability and Popularity
   - Energy and Popularity
6. Studied the effect of explicit content on popularity.""")

print("\nEDA COMPLETED SUCCESSFULLY!")