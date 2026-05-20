import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.decomposition import PCA

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="User Behavior Segmentation",
    page_icon="📱",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1, h2, h3 {
    color: #111827;
}

[data-testid="metric-container"] {
    background-color: white;
    border-radius: 15px;
    padding: 15px;
    border: 1px solid #e5e7eb;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}

.stTabs [data-baseweb="tab"] {
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("📱 App User Behavior Segmentation Dashboard")

st.markdown("""
This dashboard analyzes app users using:

✅ KMeans Clustering  
✅ Hierarchical Clustering  
✅ DBSCAN Clustering  
✅ PCA Visualization  
✅ Behavioral Analytics
""")

st.markdown("---")

# -----------------------------------
# FILE PATHS
# -----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

cleaned_data_path = os.path.join(
    BASE_DIR,
    "data",
    "cleaned_app_user_behavior.csv"
)

kmeans_data_path = os.path.join(
    BASE_DIR,
    "data",
    "kmeans_clustered_data.csv"
)

hierarchical_data_path = os.path.join(
    BASE_DIR,
    "data",
    "hierarchical_clustered_data.csv"
)

dbscan_data_path = os.path.join(
    BASE_DIR,
    "data",
    "dbscan_clustered_data.csv"
)

final_clustered_path = os.path.join(
    BASE_DIR,
    "data",
    "final_clustered_users.csv"
)

# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv(cleaned_data_path)

kmeans_df = pd.read_csv(kmeans_data_path)

hierarchical_df = pd.read_csv(hierarchical_data_path)

dbscan_df = pd.read_csv(dbscan_data_path)

final_df = pd.read_csv(final_clustered_path)

# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("📌 Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Overview",
        "Visualizations",
        "Clustering",
        "PCA Visualization",
        "Heatmap",
        "Business Insights",
        "Search User",
        "Raw Data"
    ]
)

# -----------------------------------
# OVERVIEW
# -----------------------------------

if section == "Overview":

    st.header("📊 Dataset Overview")

    total_users = len(df)

    avg_engagement = round(
        df["engagement_score"].mean(),
        2
    )

    avg_sessions = round(
        df["sessions_per_week"].mean(),
        2
    )

    avg_duration = round(
        df["avg_session_duration_min"].mean(),
        2
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Users",
            total_users
        )

    with col2:
        st.metric(
            "Avg Engagement",
            avg_engagement
        )

    with col3:
        st.metric(
            "Avg Sessions",
            avg_sessions
        )

    with col4:
        st.metric(
            "Avg Session Duration",
            avg_duration
        )

    st.markdown("---")

    st.subheader("📄 Dataset Preview")

    st.dataframe(df.head(10))

# -----------------------------------
# VISUALIZATIONS
# -----------------------------------

elif section == "Visualizations":

    st.header("📈 User Behavior Visualizations")

    # ROW 1

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌍 Top Countries")

        fig, ax = plt.subplots(figsize=(6,4))

        (
            df["country"]
            .value_counts()
            .head(7)
            .plot(kind="bar", ax=ax)
        )

        plt.xticks(rotation=20)

        st.pyplot(fig)

    with col2:

        st.subheader("📱 Device Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        (
            df["device_type"]
            .value_counts()
            .plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )
        )

        plt.ylabel("")

        st.pyplot(fig)

    # ROW 2

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("💳 Subscription Types")

        fig, ax = plt.subplots(figsize=(6,4))

        (
            df["subscription_type"]
            .value_counts()
            .plot(kind="bar", ax=ax)
        )

        st.pyplot(fig)

    with col2:

        st.subheader("🧑 Gender Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        (
            df["gender"]
            .value_counts()
            .plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )
        )

        plt.ylabel("")

        st.pyplot(fig)

    # ROW 3

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📊 Engagement Score Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.hist(
            df["engagement_score"],
            bins=20
        )

        st.pyplot(fig)

    with col2:

        st.subheader("📈 Sessions vs Active Minutes")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.scatter(
            df["sessions_per_week"],
            df["daily_active_minutes"],
            alpha=0.5
        )

        ax.set_xlabel("Sessions Per Week")

        ax.set_ylabel("Daily Active Minutes")

        st.pyplot(fig)

    # ROW 4

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("⭐ Engagement Score by Cluster")

        fig, ax = plt.subplots(figsize=(6,4))

        sns.boxplot(
            data=final_df,
            x="Cluster_Label",
            y="engagement_score",
            ax=ax
        )

        plt.xticks(rotation=10)

        st.pyplot(fig)

    with col2:

        st.subheader("⏱ Session Duration by Cluster")

        fig, ax = plt.subplots(figsize=(6,4))

        sns.boxplot(
            data=final_df,
            x="Cluster_Label",
            y="avg_session_duration_min",
            ax=ax
        )

        plt.xticks(rotation=10)

        st.pyplot(fig)

# -----------------------------------
# CLUSTERING
# -----------------------------------

elif section == "Clustering":

    st.header("🧠 Clustering Analysis")

    tab1, tab2, tab3 = st.tabs(
        [
            "KMeans",
            "Hierarchical",
            "DBSCAN"
        ]
    )

    # -----------------------------------
    # KMEANS
    # -----------------------------------

    with tab1:

        st.subheader("KMeans Cluster Distribution")

        col1, col2 = st.columns(2)

        with col1:

            fig, ax = plt.subplots(figsize=(6,4))

            (
                kmeans_df["Cluster"]
                .value_counts()
                .plot(kind="bar", ax=ax)
            )

            st.pyplot(fig)

        with col2:

            fig, ax = plt.subplots(figsize=(6,4))

            scatter = ax.scatter(
                final_df["sessions_per_week"],
                final_df["engagement_score"],
                c=final_df["Cluster"]
            )

            ax.set_xlabel("Sessions Per Week")

            ax.set_ylabel("Engagement Score")

            st.pyplot(fig)

        st.success("""
        KMeans produced the best clustering performance
        with balanced user groups.
        """)

    # -----------------------------------
    # HIERARCHICAL
    # -----------------------------------

    with tab2:

        st.subheader("Hierarchical Clustering")

        col1, col2 = st.columns(2)

        with col1:

            fig, ax = plt.subplots(figsize=(6,4))

            (
                hierarchical_df["Cluster"]
                .value_counts()
                .plot(kind="bar", ax=ax)
            )

            st.pyplot(fig)

        with col2:

            fig, ax = plt.subplots(figsize=(6,4))

            scatter = ax.scatter(
                hierarchical_df["sessions_per_week"],
                hierarchical_df["engagement_score"],
                c=hierarchical_df["Cluster"]
            )

            ax.set_xlabel("Sessions Per Week")

            ax.set_ylabel("Engagement Score")

            st.pyplot(fig)

        st.info("""
        Hierarchical clustering produced smaller
        and less separated clusters.
        """)

    # -----------------------------------
    # DBSCAN
    # -----------------------------------

    with tab3:

        st.subheader("DBSCAN Clustering")

        col1, col2 = st.columns(2)

        with col1:

            fig, ax = plt.subplots(figsize=(6,4))

            (
                dbscan_df["Cluster"]
                .value_counts()
                .plot(kind="bar", ax=ax)
            )

            st.pyplot(fig)

        with col2:

            fig, ax = plt.subplots(figsize=(6,4))

            scatter = ax.scatter(
                dbscan_df["sessions_per_week"],
                dbscan_df["engagement_score"],
                c=dbscan_df["Cluster"]
            )

            ax.set_xlabel("Sessions Per Week")

            ax.set_ylabel("Engagement Score")

            st.pyplot(fig)

        st.warning("""
        DBSCAN marked many users as noise (-1 cluster),
        resulting in weaker clustering quality.
        """)

# -----------------------------------
# PCA VISUALIZATION
# -----------------------------------

elif section == "PCA Visualization":

    st.header("📉 PCA Cluster Visualization")

    features = [
        "sessions_per_week",
        "avg_session_duration_min",
        "daily_active_minutes",
        "feature_clicks_per_session",
        "notifications_opened_per_week",
        "in_app_search_count",
        "pages_viewed_per_session",
        "content_downloads",
        "social_shares",
        "engagement_score"
    ]

    X = final_df[features]

    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(X)

    pca_df = pd.DataFrame()

    pca_df["PCA1"] = pca_result[:, 0]

    pca_df["PCA2"] = pca_result[:, 1]

    pca_df["Cluster"] = final_df["Cluster_Label"]

    fig, ax = plt.subplots(figsize=(10,6))

    sns.scatterplot(
        data=pca_df,
        x="PCA1",
        y="PCA2",
        hue="Cluster",
        ax=ax
    )

    st.pyplot(fig)

# -----------------------------------
# HEATMAP
# -----------------------------------

elif section == "Heatmap":

    st.header("🔥 Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(14,10))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        annot_kws={"size": 7}
    )

    st.pyplot(fig)

# -----------------------------------
# BUSINESS INSIGHTS
# -----------------------------------

elif section == "Business Insights":

    st.header("💼 Business Insights")

    st.markdown("""
    ### 🟢 High Engagement Users
    - Loyalty rewards
    - Premium upselling
    - Referral campaigns

    ### 🟡 Moderate Engagement Users
    - Personalized notifications
    - Feature recommendations
    - Engagement improvement campaigns

    ### 🔴 Low Engagement / At-Risk Users
    - Retention offers
    - Re-engagement emails
    - Better onboarding support
    """)

# -----------------------------------
# SEARCH USER
# -----------------------------------

elif section == "Search User":

    st.header("🔍 Search User Details")

    user_id = st.number_input(
        "Enter User ID",
        min_value=int(final_df["user_id"].min()),
        max_value=int(final_df["user_id"].max()),
        step=1
    )

    if st.button("Search"):

        user_data = final_df[
            final_df["user_id"] == user_id
        ]

        if not user_data.empty:

            st.success("User Found")

            st.dataframe(user_data)

        else:

            st.error("User Not Found")

# -----------------------------------
# RAW DATA
# -----------------------------------

elif section == "Raw Data":

    st.header("📋 Full Dataset")

    st.dataframe(final_df)

    st.download_button(
        label="⬇ Download Dataset",
        data=final_df.to_csv(index=False),
        file_name="final_clustered_users.csv",
        mime="text/csv"
    )

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.caption(
    "Built using Streamlit | Unsupervised Machine Learning Project"
)