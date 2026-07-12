import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Read Dataset
customer_data = pd.read_csv("data/Mall_Customers.csv")

# Display Dataset Information
print("FIRST 5 ROWS")
print(customer_data.head())


print("DATASET SHAPE")
print(customer_data.shape)


print("COLUMN NAMES")
print(customer_data.columns)


print("MISSING VALUES")
print(customer_data.isnull().sum())


# Select Features

X = customer_data[['Annual Income (k$)', 'Spending Score (1-100)']]


# Elbow Method

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# KMeans Clustering

kmeans = KMeans(n_clusters=5, random_state=42)

customer_data["Cluster"] = kmeans.fit_predict(X)

# Display Clustered Dataset
print("CLUSTERED DATA")
print(customer_data.head(10))

# Cluster Summary
cluster_summary = (
    customer_data["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_summary.columns = ["Cluster", "Number of Customers"]


print("CUSTOMERS IN EACH CLUSTER")
print(cluster_summary)
# Scatter Plot

plt.figure(figsize=(8,6))

plt.scatter(
    customer_data["Annual Income (k$)"],
    customer_data["Spending Score (1-100)"],
    c=customer_data["Cluster"],
    cmap="viridis",
    s=60
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

customer_data.to_csv("data/customer_segmented.csv", index=False)

print("\nClustered dataset saved successfully!")
print("File Name : customer_segmented.csv")