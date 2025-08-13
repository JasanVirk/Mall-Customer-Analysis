import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from warnings import filterwarnings

# ===============================
# Settings & Configurations
# ===============================
filterwarnings('ignore')
sns.set_style("whitegrid")
sns.set_palette("Set2")
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

DATASET_FILE = r"C:\Users\loq\OneDrive\文档\SkillCraft\Project2\Mall_Customers.csv"

print("Starting Customer Segmentation Analysis...")

# ===============================
# Data Loading
# ===============================
print("\n--- Data Loading & Initial Review ---")
try:
    df = pd.read_csv(DATASET_FILE)
    print(f"Dataset '{DATASET_FILE}' loaded successfully.")
except FileNotFoundError:
    print(f"Error: Dataset '{DATASET_FILE}' not found. Please check the file path.")
    exit()

print("\nDataset Head:")
print(df.head())
print("\nDataset Info:")
df.info()
print("\nBasic Statistics:")
print(df.describe())
print("\nMissing Values Count:")
print(df.isnull().sum())
if df.isnull().sum().any():
    print("Note: Missing values detected. Further handling may be required.")
else:
    print("No missing values. Data is clean.")

# ===============================
# Data Preprocessing
# ===============================
print("\n--- Data Preprocessing & Feature Preparation ---")
le = LabelEncoder()
df['Gender_Encoded'] = le.fit_transform(df['Gender'])
print(f"Gender encoded. Mapping: {list(le.classes_)} -> {le.transform(list(le.classes_))}")

clustering_features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Gender_Encoded']
X = df[clustering_features].copy()
print(f"Features selected for clustering: {clustering_features}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeatures scaled successfully (first 5 rows of scaled data):")
print(pd.DataFrame(X_scaled, columns=clustering_features).head())

# ===============================
# Optimal K Determination
# ===============================
print("\n--- Optimal K Determination ---")
wcss, silhouette_scores, davies_bouldin_scores = [], [], []
k_candidates = range(2, 11)
colors = sns.color_palette("Set2", 3)

for k in k_candidates:
    kmeans_model = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans_model.fit(X_scaled)
    wcss.append(kmeans_model.inertia_)
    
    labels = kmeans_model.labels_
    silhouette_scores.append(silhouette_score(X_scaled, labels))
    davies_bouldin_scores.append(davies_bouldin_score(X_scaled, labels))

plt.figure(figsize=(20, 7))

plt.subplot(1, 3, 1)
plt.plot(k_candidates, wcss, marker='o', linestyle='--', color=colors[0])
plt.title('Elbow Method (WCSS)')
plt.xlabel('Number of clusters (K)')
plt.ylabel('WCSS')
plt.grid(True, linestyle=':', alpha=0.7)
plt.xticks(k_candidates)

plt.subplot(1, 3, 2)
plt.plot(k_candidates, silhouette_scores, marker='o', linestyle='--', color=colors[1])
plt.title('Silhouette Score')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Silhouette Score')
plt.grid(True, linestyle=':', alpha=0.7)
plt.xticks(k_candidates)
if silhouette_scores:
    max_silhouette_k = k_candidates[np.argmax(silhouette_scores)]
    plt.axvline(x=max_silhouette_k, color='red', linestyle='--', label=f'Max at K={max_silhouette_k}')
    plt.legend()

plt.subplot(1, 3, 3)
plt.plot(k_candidates, davies_bouldin_scores, marker='o', linestyle='--', color=colors[2])
plt.title('Davies-Bouldin Index')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Index')
plt.grid(True, linestyle=':', alpha=0.7)
plt.xticks(k_candidates)
if davies_bouldin_scores:
    min_davies_bouldin_k = k_candidates[np.argmin(davies_bouldin_scores)]
    plt.axvline(x=min_davies_bouldin_k, color='red', linestyle='--', label=f'Min at K={min_davies_bouldin_k}')
    plt.legend()

plt.suptitle('Evaluation Metrics for Optimal K', fontsize=16, y=1.03)
plt.tight_layout()
plt.show()

# ===============================
# Clustering with Optimal K
# ===============================
optimal_k = 5
print(f"\nOptimal K chosen: {optimal_k}")
final_kmeans_model = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = final_kmeans_model.fit_predict(X_scaled)

print(f"Clustering completed. {optimal_k} customer segments identified.")
print("\nCustomer count per segment:")
print(df['Cluster'].value_counts().sort_index())

# ===============================
# Segment Analysis
# ===============================
unscaled_centroids = scaler.inverse_transform(final_kmeans_model.cluster_centers_)
centroids_df = pd.DataFrame(unscaled_centroids, columns=clustering_features)
centroids_df['Cluster'] = centroids_df.index.astype(int)
print("\nSegment Centroids:")
print(centroids_df)

segment_profiles = df.groupby('Cluster')[clustering_features].mean()
gender_distribution_per_segment = df.groupby('Cluster')['Gender'].value_counts(normalize=True).unstack(fill_value=0)
print("\nAverage Feature Values per Segment:")
print(segment_profiles)
print("\nGender Distribution per Segment:")
print(gender_distribution_per_segment)

# ===============================
# Segment Profile Bar Plots
# ===============================
plt.figure(figsize=(16, 10))
for i, feature in enumerate(clustering_features):
    plt.subplot(2, 2, i + 1)
    ax = sns.barplot(x=segment_profiles.index, y=feature, data=segment_profiles, palette="Set2")
    plt.title(f'Average {feature} per Segment')
    plt.xlabel('Segment ID')
    plt.ylabel(feature)
    plt.grid(axis='y', linestyle=':', alpha=0.7)
    # Add labels
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.1f}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='bottom', fontsize=8, color='black')
plt.tight_layout()
plt.suptitle('Comparison of Segment Profiles', fontsize=16, y=1.02)
plt.show()

# ===============================
# PCA Visualization
# ===============================
print("\n--- Visualizing Segments with PCA ---")
pca = PCA(n_components=2, random_state=42)
pca_transformed_data = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(data=pca_transformed_data, columns=['PC1', 'PC2'])
pca_df['Cluster'] = df['Cluster']
pca_df['Gender'] = df['Gender']

plt.figure(figsize=(12, 8))
sns.scatterplot(
    x='PC1',
    y='PC2',
    hue='Cluster',
    style='Gender',
    data=pca_df,
    palette='Set2',
    s=100,
    alpha=0.85,
    edgecolor='black',
    linewidth=0.3
)
plt.title('Customer Segments (PCA Projection)')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% Variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% Variance)')
plt.legend(title='Segments', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

print(f"\nTotal variance explained by PCA: {pca.explained_variance_ratio_.sum()*100:.2f}%")

print("\n--- Analysis Complete ---")
