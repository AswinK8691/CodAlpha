"""
Exploratory Data Analysis (EDA) - Sales Business Data
This script performs a comprehensive analysis of sales transaction data to identify
patterns, trends, anomalies, and potential data issues.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

print("=" * 80)
print("EXPLORATORY DATA ANALYSIS (EDA) - SALES DATA")
print("=" * 80)

# Load the dataset
df = pd.read_csv('sales_data.csv')

print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows:")
print(df.head())

# ============================================================================
# SECTION 2: DATA STRUCTURE AND DATA TYPES
# ============================================================================

print("\n2. DATA STRUCTURE AND DATA TYPES")
print("-" * 80)
print("\nData Types:")
print(df.dtypes)
print("\nDataset Info:")
df.info()

# ============================================================================
# SECTION 3: STATISTICAL SUMMARY
# ============================================================================

print("\n3. STATISTICAL SUMMARY")
print("-" * 80)
print("\nNumerical Columns Summary:")
print(df.describe().round(2))

print("\nCategorical Columns Summary:")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

# ============================================================================
# SECTION 4: MISSING VALUES AND DATA QUALITY
# ============================================================================

print("\n4. DATA QUALITY - MISSING VALUES")
print("-" * 80)
missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
})
print(missing_data)

# ============================================================================
# SECTION 5: MEANINGFUL QUESTIONS AND INSIGHTS
# ============================================================================

print("\n5. BUSINESS QUESTIONS AND INSIGHTS")
print("-" * 80)

# Question 1: Revenue Analysis by Product Category
print("\nQ1: What are the revenue drivers by product category?")
revenue_by_category = df.groupby('product_category').agg({
    'total_amount': ['sum', 'mean', 'count'],
    'quantity': 'sum'
}).round(2)
revenue_by_category.columns = ['Total_Revenue', 'Avg_Transaction_Value', 'Transaction_Count', 'Total_Quantity']
print(revenue_by_category.sort_values('Total_Revenue', ascending=False))

# Question 2: Regional Performance
print("\nQ2: Which regions are performing best?")
regional_performance = df.groupby('region').agg({
    'total_amount': ['sum', 'mean'],
    'transaction_id': 'count'
}).round(2)
regional_performance.columns = ['Total_Revenue', 'Avg_Transaction_Value', 'Transaction_Count']
print(regional_performance.sort_values('Total_Revenue', ascending=False))

# Question 3: Customer Demographics Impact
print("\nQ3: How does customer age impact spending?")
df['age_group'] = pd.cut(df['customer_age'], bins=[0, 25, 35, 45, 60], 
                          labels=['18-25', '26-35', '36-45', '46+'])
age_analysis = df.groupby('age_group').agg({
    'total_amount': ['mean', 'sum'],
    'customer_id': 'count'
}).round(2)
age_analysis.columns = ['Avg_Spending', 'Total_Revenue', 'Customer_Count']
print(age_analysis)

# Question 4: Payment Method Preference
print("\nQ4: What are customer payment preferences?")
payment_analysis = df['payment_method'].value_counts()
print(payment_analysis)
print(f"\nPayment Method Revenue Impact:")
payment_revenue = df.groupby('payment_method')['total_amount'].agg(['sum', 'mean', 'count']).round(2)
payment_revenue.columns = ['Total_Revenue', 'Avg_Transaction', 'Count']
print(payment_revenue)

# Question 5: Discount Impact
print("\nQ5: What is the impact of discounts on sales volume and revenue?")
print(f"Average Discount: {df['discount_percentage'].mean():.2f}%")
print(f"Max Discount: {df['discount_percentage'].max()}%")
discount_analysis = df.groupby(pd.cut(df['discount_percentage'], bins=5)).agg({
    'total_amount': ['mean', 'count'],
    'quantity': 'mean'
}).round(2)
print("\nSales metrics by discount range:")
print(discount_analysis)

# ============================================================================
# SECTION 6: TRENDS AND PATTERNS
# ============================================================================

print("\n6. TRENDS AND PATTERNS")
print("-" * 80)

# Time series trend
df['date'] = pd.to_datetime(df['date'])
daily_revenue = df.groupby(df['date'].dt.date)['total_amount'].agg(['sum', 'count', 'mean']).round(2)
print("\nDaily Revenue Trend (first 10 days):")
print(daily_revenue.head(10))

# Product Rating Pattern
print("\nProduct Rating Distribution:")
print(df['product_rating'].describe().round(2))

print("\nAverage Rating by Category:")
rating_by_category = df.groupby('product_category')['product_rating'].mean().sort_values(ascending=False).round(2)
print(rating_by_category)

# ============================================================================
# SECTION 7: ANOMALIES AND OUTLIERS
# ============================================================================

print("\n7. ANOMALIES AND OUTLIERS DETECTION")
print("-" * 80)

# Price Outliers using IQR method
Q1_price = df['unit_price'].quantile(0.25)
Q3_price = df['unit_price'].quantile(0.75)
IQR_price = Q3_price - Q1_price
price_outliers = df[(df['unit_price'] < Q1_price - 1.5*IQR_price) | 
                     (df['unit_price'] > Q3_price + 1.5*IQR_price)]
print(f"\nPrice Outliers Detected: {len(price_outliers)} records")
if len(price_outliers) > 0:
    print("Outlier transactions:")
    print(price_outliers[['transaction_id', 'product_category', 'unit_price', 'total_amount']])

# Amount Outliers
Q1_amount = df['total_amount'].quantile(0.25)
Q3_amount = df['total_amount'].quantile(0.75)
IQR_amount = Q3_amount - Q1_amount
amount_outliers = df[(df['total_amount'] < Q1_amount - 1.5*IQR_amount) | 
                      (df['total_amount'] > Q3_amount + 1.5*IQR_amount)]
print(f"\nRevenue Outliers Detected: {len(amount_outliers)} records")
print(f"Range: ${amount_outliers['total_amount'].min():.2f} - ${amount_outliers['total_amount'].max():.2f}")

# Unusual Shipping Times
print("\nShipping Days Statistics:")
print(df['shipping_days'].describe().round(2))
print(f"\nAnomalous Shipping (>7 days): {len(df[df['shipping_days'] > 7])} records")

# ============================================================================
# SECTION 8: HYPOTHESIS TESTING AND VALIDATION
# ============================================================================

print("\n8. HYPOTHESES TESTING")
print("-" * 80)

# Hypothesis 1: Higher discounts lead to higher quantity sales
print("\nH1: Higher discounts correlate with higher quantity sales")
correlation = df['discount_percentage'].corr(df['quantity'])
print(f"Correlation coefficient: {correlation:.3f}")
print(f"Result: {'SUPPORTED' if correlation > 0.3 else 'NOT SUPPORTED' if correlation > -0.3 else 'OPPOSITE'}")

# Hypothesis 2: Product ratings impact purchase behavior
print("\nH2: Higher rated products have higher sales volume")
rating_quantity_corr = df['product_rating'].corr(df['quantity'])
print(f"Correlation coefficient: {rating_quantity_corr:.3f}")
print(f"Result: {'SUPPORTED' if rating_quantity_corr > 0.1 else 'WEAK'}")

# Hypothesis 3: Regional differences in spending
print("\nH3: Regions have significantly different average transaction values")
north_avg = df[df['region'] == 'North']['total_amount'].mean()
south_avg = df[df['region'] == 'South']['total_amount'].mean()
east_avg = df[df['region'] == 'East']['total_amount'].mean()
west_avg = df[df['region'] == 'West']['total_amount'].mean()
print(f"North Avg: ${north_avg:.2f}, South Avg: ${south_avg:.2f}")
print(f"East Avg: ${east_avg:.2f}, West Avg: ${west_avg:.2f}")
max_diff = max(north_avg, south_avg, east_avg, west_avg) - min(north_avg, south_avg, east_avg, west_avg)
print(f"Max Regional Difference: ${max_diff:.2f}")

# Hypothesis 4: Younger customers buy more frequently
print("\nH4: Younger customers make more frequent purchases")
young_customers = df[df['customer_age'] < 30].groupby('customer_id').size()
older_customers = df[df['customer_age'] >= 40].groupby('customer_id').size()
print(f"Avg purchases (Age <30): {young_customers.mean():.2f}")
print(f"Avg purchases (Age >=40): {older_customers.mean():.2f}")

# ============================================================================
# SECTION 9: DATA ISSUES AND PROBLEMS
# ============================================================================

print("\n9. POTENTIAL DATA ISSUES AND PROBLEMS")
print("-" * 80)

issues = []

# Issue 1: Negative or Zero values check
if (df['total_amount'] <= 0).any():
    issues.append("⚠️  Found non-positive total_amount values")

if (df['quantity'] <= 0).any():
    issues.append("⚠️  Found zero or negative quantities")

if (df['unit_price'] <= 0).any():
    issues.append("⚠️  Found zero or negative unit prices")

# Issue 2: Logical consistency (total_amount should be quantity * unit_price * (1 - discount/100))
df['expected_amount'] = (df['quantity'] * df['unit_price'] * (1 - df['discount_percentage']/100)).round(2)
mismatches = df[df['total_amount'] != df['expected_amount']]
if len(mismatches) > 0:
    issues.append(f"⚠️  Found {len(mismatches)} records where total_amount doesn't match quantity*price*(1-discount)")

# Issue 3: Customer age validation
if (df['customer_age'] < 18).any() or (df['customer_age'] > 120).any():
    issues.append("⚠️  Found invalid customer ages (outside 18-120 range)")

# Issue 4: Rating values validation
if (df['product_rating'] < 1).any() or (df['product_rating'] > 5).any():
    issues.append("⚠️  Found product ratings outside 1-5 range")

# Issue 5: Shipping days anomaly
if (df['shipping_days'] < 0).any():
    issues.append("⚠️  Found negative shipping days")

# Issue 6: Discount percentage validation
if (df['discount_percentage'] < 0).any() or (df['discount_percentage'] > 100).any():
    issues.append("⚠️  Found discount percentages outside 0-100 range")

# Issue 7: Duplicate transaction IDs
if df['transaction_id'].duplicated().any():
    issues.append("⚠️  Found duplicate transaction IDs")

# Issue 8: Date consistency
if (df['date'] > pd.Timestamp.now()).any():
    issues.append("⚠️  Found future transaction dates")

if len(issues) == 0:
    print("✓ No critical data quality issues detected!")
else:
    for issue in issues:
        print(issue)

# ============================================================================
# SECTION 10: CUSTOMER SEGMENTATION
# ============================================================================

print("\n10. CUSTOMER SEGMENTATION INSIGHTS")
print("-" * 80)

customer_summary = df.groupby('customer_id').agg({
    'total_amount': 'sum',
    'transaction_id': 'count',
    'customer_age': 'first',
    'customer_gender': 'first',
    'region': 'first'
}).rename(columns={'total_amount': 'total_spent', 'transaction_id': 'purchase_count'})

customer_summary['avg_purchase_value'] = customer_summary['total_spent'] / customer_summary['purchase_count']

print(f"\nTotal Unique Customers: {len(customer_summary)}")
print(f"\nCustomer Value Distribution:")
print(customer_summary['total_spent'].describe().round(2))

# Identify high-value customers (top 20%)
high_value_threshold = customer_summary['total_spent'].quantile(0.80)
high_value_customers = customer_summary[customer_summary['total_spent'] >= high_value_threshold]
print(f"\nHigh-Value Customers (Top 20%): {len(high_value_customers)}")
print(f"Minimum Spend for High-Value: ${high_value_threshold:.2f}")
print(f"These customers account for: {high_value_customers['total_spent'].sum() / customer_summary['total_spent'].sum() * 100:.1f}% of total revenue")

# ============================================================================
# SECTION 11: SUMMARY AND RECOMMENDATIONS
# ============================================================================

print("\n11. SUMMARY AND KEY RECOMMENDATIONS")
print("-" * 80)

total_revenue = df['total_amount'].sum()
total_transactions = len(df)
avg_transaction_value = df['total_amount'].mean()

print(f"\nKey Metrics:")
print(f"  • Total Revenue: ${total_revenue:,.2f}")
print(f"  • Total Transactions: {total_transactions}")
print(f"  • Average Transaction Value: ${avg_transaction_value:.2f}")
print(f"  • Average Discount Applied: {df['discount_percentage'].mean():.2f}%")
print(f"  • Average Customer Age: {df['customer_age'].mean():.1f} years")

top_category = revenue_by_category.loc[revenue_by_category['Total_Revenue'].idxmax()]
print(f"\nTop Performing Category: {revenue_by_category['Total_Revenue'].idxmax()}")
print(f"  • Revenue: ${top_category['Total_Revenue']:,.2f}")
print(f"  • Average Transaction: ${top_category['Avg_Transaction_Value']:.2f}")

print("\nRecommendations:")
print("  1. Focus on high-value customer retention strategies")
print("  2. Investigate discount impact - ensure they drive volume without hurting margins")
print("  3. Expand operations in top-performing regions")
print("  4. Target age groups with highest spending potential")
print("  5. Improve product quality/service to increase ratings")
print("  6. Optimize shipping times for customer satisfaction")
print("  7. Monitor payment method preferences for payment integration")

print("\n" + "=" * 80)
print("EDA ANALYSIS COMPLETE")
print("=" * 80)
