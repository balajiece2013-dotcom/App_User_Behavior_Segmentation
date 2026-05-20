# 📱 App User Behavior Segmentation Using Unsupervised Machine Learning

## 📌 Project Overview

This project focuses on analyzing large-scale app user behavior data using **Unsupervised Machine Learning** techniques.  
The objective is to identify different groups of users based on their engagement patterns, activity levels, and interaction behavior within the application.

By applying clustering algorithms such as **KMeans**, **Hierarchical Clustering**, and **DBSCAN**, the project successfully segments users into meaningful behavioral groups like:

- High Engagement Users
- Moderate Engagement Users
- Low Engagement / At-Risk Users

The project also includes an interactive **Streamlit Dashboard** for visualizing user behavior insights and clustering results.

---

# 🎯 Problem Statement

Modern applications generate massive amounts of user interaction data.  
However, understanding user behavior without predefined labels is challenging.

This project aims to:

- Analyze user engagement behavior
- Group similar users together
- Detect at-risk users
- Support personalized marketing and retention strategies
- Improve business decision-making using behavioral insights

---

# 🧠 Skills & Technologies Used

## 📊 Data Analysis
- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Data Visualization

## 🤖 Machine Learning
- Unsupervised Learning
- KMeans Clustering
- Hierarchical Clustering
- DBSCAN Clustering
- PCA (Principal Component Analysis)

## 🛠 Tools & Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

---

# 📂 Dataset Information

The dataset contains app user behavior information including:

- User demographics
- Session activity
- Engagement metrics
- Device information
- Subscription details
- Search activity
- Feature interaction
- Churn indicators

### Dataset Size
- **Rows:** 50,000
- **Columns:** 25

---

# 🔄 Project Workflow

## 1️⃣ Data Collection
Collected app user behavior dataset containing engagement and interaction metrics.

## 2️⃣ Data Understanding
Analyzed:
- Data types
- Missing values
- Statistical summaries
- Feature distributions

## 3️⃣ Data Cleaning
Performed:
- Missing value handling
- Data consistency checks
- Null value treatment

## 4️⃣ Feature Selection
Selected important behavioral features such as:
- Sessions per week
- Session duration
- Engagement score
- Active minutes
- Feature clicks
- Content downloads

## 5️⃣ Data Scaling
Applied **StandardScaler** to normalize feature values for clustering.

## 6️⃣ Clustering Models
Implemented multiple clustering algorithms:
- KMeans Clustering
- Hierarchical Clustering
- DBSCAN Clustering

## 7️⃣ Optimal Cluster Selection
Used the **Elbow Method** to determine the best number of clusters.

## 8️⃣ PCA Visualization
Applied PCA for dimensionality reduction and cluster visualization.

## 9️⃣ Cluster Profiling
Analyzed:
- User behavior patterns
- Engagement levels
- Churn risk
- Cluster-wise activity

## 🔟 Business Insight Generation
Mapped clusters to actionable business strategies.

---

# 📊 Exploratory Data Analysis

The project includes several visualizations such as:

- Country distribution
- Device type analysis
- Subscription type analysis
- Engagement score distribution
- Correlation heatmap
- Session activity analysis

---

# 🧠 Clustering Algorithms Used

## ✅ KMeans Clustering
- Produced balanced clusters
- Best overall performance
- Used as final clustering model

### Silhouette Score

```python
0.0767
```

---

## ✅ Hierarchical Clustering
- Generated smaller clusters
- Useful for hierarchical relationship analysis

### Silhouette Score

```python
0.0257
```

---

## ✅ DBSCAN Clustering
- Identified noise/outlier users
- Produced lower clustering quality for this dataset

### Silhouette Score

```python
-0.1880
```

---

# 📉 PCA Visualization

Principal Component Analysis (PCA) was used to reduce dimensions and visualize cluster separation in 2D space.

This helped validate that the selected features captured meaningful user behavior patterns.

---

# 👥 User Segments Identified

## 🟢 High Engagement Users

### Characteristics
- High engagement score
- Frequent sessions
- Longer session duration
- Low churn risk

### Business Actions
- Loyalty rewards
- Premium upselling
- Referral campaigns

---

## 🟡 Moderate Engagement Users

### Characteristics
- Average engagement
- Consistent app usage
- Moderate interaction levels

### Business Actions
- Personalized recommendations
- Feature awareness campaigns
- Notification optimization

---

## 🔴 Low Engagement / At-Risk Users

### Characteristics
- Lower activity levels
- Reduced interaction
- Higher churn probability

### Business Actions
- Retention offers
- Re-engagement campaigns
- Improved onboarding support

---

# 📊 Streamlit Dashboard Features

The project includes an interactive dashboard with:

✅ Dataset Overview  
✅ KPI Metrics  
✅ Interactive Visualizations  
✅ Cluster Analysis  
✅ PCA Visualization  
✅ Correlation Heatmap  
✅ User Search Functionality  
✅ Business Insights  
✅ Dataset Download Option  

---

# 📈 Project Results

## ✅ Successful User Segmentation
Segmented 50,000 users into meaningful behavioral groups.

## ✅ Business-Oriented Insights
Generated actionable insights for:
- Retention
- Marketing
- Personalization
- Product optimization

## ✅ Multiple Clustering Comparison
Compared:
- KMeans
- Hierarchical
- DBSCAN

## ✅ Interactive Dashboard
Built a professional Streamlit dashboard for visualization and analysis.

---

# 📁 Project Structure

```text
App_User_Behavior_Segmentation/
│
├── app/
│   └── app.py
│
├── data/
│   ├── cleaned_app_user_behavior.csv
│   ├── scaled_user_data.csv
│   ├── kmeans_clustered_data.csv
│   ├── hierarchical_clustered_data.csv
│   ├── dbscan_clustered_data.csv
│   └── final_clustered_users.csv
│
├── src/
│   ├── preprocess.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── kmeans_clustering.py
│   ├── hierarchical_clustering.py
│   ├── dbscan_clustering.py
│   ├── pca_visualization.py
│   └── cluster_profiling.py
│
├── requirements.txt
├── README.md
└── screenshots/
```

---

# ▶️ How to Run the Project

## 1️⃣ Clone Repository

```bash
git clone <your-repository-link>
```

---

## 2️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Run Streamlit Dashboard

```bash
streamlit run app/app.py
```

---

# 📌 Future Improvements

- Real-time user behavior tracking
- Advanced recommendation system
- Deep learning-based segmentation
- Cloud deployment
- Automated retraining pipeline

---

# 🙌 Conclusion

This project successfully demonstrated how unsupervised machine learning can be used to analyze app user behavior and generate valuable business insights.

The combination of:
- Data preprocessing
- Clustering techniques
- PCA visualization
- Interactive dashboards

helped create a scalable and business-ready user segmentation system.

---

# 👨‍💻 Author

## Balaji Venkatesan

Aspiring Data Scientist | Machine Learning Enthusiast 🚀