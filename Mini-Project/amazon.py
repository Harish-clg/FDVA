import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set(style="whitegrid")

file_name = 'Amazon_Combined_Data.xlsx'
try:
    df = pd.read_excel(file_name)
    print(f"Successfully loaded '{file_name}'")
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

print(df.head())

print(df.info())

print("\n--- 2. Data Preprocessing ---")

print(df.isnull().sum())

df.rename(columns={
    'Product Category': 'Product_Category',
    'Price(Dollar)': 'Price_Dollar',
    'Number of  reviews': 'Number_of_Reviews',
    'Order Date': 'Order_Date'
}, inplace=True)
print(f"New columns: {df.columns.to_list()}")

if 'Price_Dollar' in df.columns:
    df['Price_Dollar'] = pd.to_numeric(df['Price_Dollar'], errors='coerce')
else:
    print("Column 'Price_Dollar' not found.")

if 'Number_of_Reviews' in df.columns:
    df['Number_of_Reviews'] = pd.to_numeric(df['Number_of_Reviews'], errors='coerce')
else:
    print("Column 'Number_of_Reviews' not found.")

if 'Order_Date' in df.columns:
    df['Order_Date'] = pd.to_datetime(df['Order_Date'], errors='coerce')
else:
    print("Column 'Order_Date' not found.")

if 'Product_Category' in df.columns:
    df['Product_Category'] = df['Product_Category'].str.strip()
else:
    print("Column 'Product_Category' not found.")

key_cols = ['Price_Dollar', 'Number_of_Reviews', 'Order_Date', 'Product_Category']
df.dropna(subset=key_cols, inplace=True)
print(f"\nDropped rows with missing values in key columns. New shape: {df.shape}")

print(df.info())

print("\n--- 3. Summary Statistics ---")

if 'Price_Dollar' in df.columns and 'Number_of_Reviews' in df.columns:
    print(df[['Price_Dollar', 'Number_of_Reviews']].describe())
else:
    print("Could not generate numeric descriptive statistics. 'Price_Dollar' or 'Number_of_Reviews' missing.")

if 'Product_Category' in df.columns:
    print(df['Product_Category'].value_counts())
else:
    print("Could not generate frequency counts. 'Product_Category' missing.")

print("\n--- 4. Visual Analysis (Saving plots to files) ---")

try:
    plt.figure(figsize=(12, 8))
    category_reviews = df.groupby('Product_Category')['Number_of_Reviews'].sum().sort_values(ascending=False)
    sns.barplot(y=category_reviews.index, x=category_reviews.values, orient='h')
    plt.title('Total Number of Reviews by Product Category', fontsize=16)
    plt.xlabel('Total Number of Reviews', fontsize=12)
    plt.ylabel('Product Category', fontsize=12)
    plt.tight_layout()
    plt.savefig('total_reviews_by_category.png')
    print("Saved 'total_reviews_by_category.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting total reviews by category: {e}")

try:
    plt.figure(figsize=(12, 8))
    category_price = df.groupby('Product_Category')['Price_Dollar'].mean().sort_values(ascending=False)
    sns.barplot(y=category_price.index, x=category_price.values, orient='h')
    plt.title('Average Price ($) by Product Category', fontsize=16)
    plt.xlabel('Average Price ($)', fontsize=12)
    plt.ylabel('Product Category', fontsize=12)
    plt.tight_layout()
    plt.savefig('average_price_by_category.png')
    print("Saved 'average_price_by_category.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting average price by category: {e}")

try:
    df_time = df.set_index('Order_Date')
    monthly_reviews = df_time.resample('M')['Number_of_Reviews'].sum()
    plt.figure(figsize=(14, 7))
    monthly_reviews.plot(kind='line')
    plt.title('Total Number of Reviews Over Time (Monthly)', fontsize=16)
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Total Number of Reviews', fontsize=12)
    plt.tight_layout()
    plt.savefig('reviews_over_time.png')
    print("Saved 'reviews_over_time.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting reviews over time: {e}")

try:
    plt.figure(figsize=(10, 6))
    sample_df = df.sample(n=min(5000, len(df)))
    sns.scatterplot(x='Price_Dollar', y='Number_of_Reviews', data=sample_df, alpha=0.5)
    plt.title('Relationship Between Price ($) and Number of Reviews', fontsize=16)
    plt.xlabel('Price ($)', fontsize=12)
    plt.ylabel('Number of Reviews', fontsize=12)
    plt.xscale('log') 
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('price_vs_reviews_scatter.png')
    print("Saved 'price_vs_reviews_scatter.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting price vs reviews scatter: {e}")

try:
    plt.figure(figsize=(8, 6))
    numeric_cols = df[['Price_Dollar', 'Number_of_Reviews']]
    corr_matrix = numeric_cols.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap (Numeric Features)', fontsize=16)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    print("Saved 'correlation_heatmap.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting correlation heatmap: {e}")

try:
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Price_Dollar'], bins=50, kde=True)
    plt.title('Distribution of Price ($)', fontsize=16)
    plt.xlabel('Price ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig('price_distribution.png')
    print("Saved 'price_distribution.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting price distribution: {e}")

try:
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Number_of_Reviews'], bins=50, kde=True)
    plt.title('Distribution of Number of Reviews', fontsize=16)
    plt.xlabel('Number of Reviews', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig('reviews_distribution.png')
    print("Saved 'reviews_distribution.png'")
    plt.clf()
except Exception as e:
    print(f"Error plotting reviews distribution: {e}")

plt.close('all')
print("\n--- 5. Insight Extraction (Done) ---")
print("Python script execution complete. All visualizations have been saved as .png files.")