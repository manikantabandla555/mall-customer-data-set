# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load Dataset
data = pd.read_csv("Mall_Customers.csv")

# Display first 5 rows
print(data.head())

# Select Features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Find Optimal Number of Clusters using Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# Create KMeans Model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

# Predict Clusters
y_kmeans = kmeans.fit_predict(X)

# Add Cluster Column
data['Cluster'] = y_kmeans

print(data.head())

# Visualize Clusters
plt.figure(figsize=(8,6))

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=y_kmeans,
    cmap='viridis',
    s=70
)

# Plot Centroids
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    color='red',
    marker='X',
    s=250,
    label='Centroids'
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.show()

# Save Output
data.to_csv("Mall_Customers_Clustered.csv", index=False)

print("\nTask Completed Successfully!")
print("Clustered dataset saved as Mall_Customers_Clustered.csv")