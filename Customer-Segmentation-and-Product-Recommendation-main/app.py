import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Customer Segmentation & Product Recommendation System

# Import Required Libraries
import streamlit as st
import pandas as pd
import numpy as np
import pickle


# Page Configuration


st.set_page_config(
    page_title="Customer Segmentation & Product Recommendation",
    page_icon="🛍️",
    layout="wide"
)


# Load Saved Models


@st.cache_resource
def load_models():

    with open(os.path.join(BASE_DIR, "customer_segmentation.pkl"), "rb") as file:
        kmeans = pickle.load(file)

    with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as file:
        scaler = pickle.load(file)

    import gzip

    with gzip.open(os.path.join(BASE_DIR, "similarity_matrix.pkl.gz"), "rb") as file:
        similarity_matrix = pickle.load(file)

    with open(os.path.join(BASE_DIR, "product_names.pkl"), "rb") as file:
        product_names = pickle.load(file)

    return kmeans, scaler, similarity_matrix, product_names


kmeans, scaler, similarity_matrix, product_names = load_models()


# Sidebar


st.sidebar.title("📂 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Customer Segmentation",
        "🛒 Product Recommendation",
        "📈 Business Insights",
        "ℹ️ About Project"
    ]
)

# HOME PAGE

if page == "🏠 Home":

    st.title("🛍️ Customer Segmentation & Product Recommendation System")

    st.markdown("""
    ## Welcome!

    This application is developed using Machine Learning techniques to perform:

    - 📊 Customer Segmentation using K-Means Clustering
    - 🛒 Product Recommendation using Cosine Similarity
    - 📈 Business Insights through Exploratory Data Analysis

    ---
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("ML Models", "3")

    with col2:
        st.metric("Clusters", "4")

    with col3:
        st.metric("Project Type", "Unsupervised ML")

    st.markdown("---")

    st.subheader("📌 Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.markdown("---")

    st.subheader("🎯 Project Objective")

    st.write("""
    The main objective of this project is to identify customer purchasing
    behaviour by segmenting customers into different groups based on their
    Recency, Frequency and Monetary values (RFM Analysis).

    The project also recommends products similar to the selected product
    using Cosine Similarity, helping businesses improve cross-selling
    and customer satisfaction.
    """)
   
# CUSTOMER SEGMENTATION PAGE


elif page == "📊 Customer Segmentation":

    st.title("📊 Customer Segmentation")

    st.markdown("""
    Enter the customer's **Recency**, **Frequency**, and **Monetary**
    values below to predict which customer segment they belong to.
    """)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (Days)",
            min_value=0.0,
            value=30.0
        )

    with col2:
        frequency = st.number_input(
            "Frequency",
            min_value=0.0,
            value=5.0
        )

    with col3:
        monetary = st.number_input(
            "Monetary Value",
            min_value=0.0,
            value=500.0
        )

    st.markdown("")

    if st.button("🔍 Predict Customer Segment"):

        input_data = np.array([[recency, frequency, monetary]])

        input_scaled = scaler.transform(input_data)

        prediction = kmeans.predict(input_scaled)[0]

        st.success(f"Predicted Customer Segment : {prediction}")

        st.markdown("---")

        if prediction == 0:

            st.info("""
### 🟢 Segment 0

These customers purchase regularly and have moderate spending habits.

**Business Strategy**

- Maintain engagement
- Recommend related products
- Offer loyalty rewards
""")

        elif prediction == 1:

            st.success("""
### 🟡 Segment 1

These are high-value customers with excellent purchasing behaviour.

**Business Strategy**

- Premium offers
- VIP membership
- Exclusive discounts
""")

        elif prediction == 2:

            st.warning("""
### 🟠 Segment 2

These customers are becoming inactive and may require re-engagement.

**Business Strategy**

- Promotional emails
- Discount coupons
- Personalized offers
""")

        else:

            st.error("""
### 🔴 Segment 3

These customers are at high risk of churn or have very low activity.

**Business Strategy**

- Win-back campaigns
- Attractive discounts
- Customer feedback surveys
""")

# PRODUCT RECOMMENDATION PAGE


elif page == "🛒 Product Recommendation":

    st.title("🛒 Product Recommendation System")

    st.markdown("""
    Select a product below and click **Recommend Products**
    to view the top 5 most similar products.
    """)

    st.markdown("---")

    selected_product = st.selectbox(
        "Select a Product",
        product_names
    )

    if st.button("🎯 Recommend Products"):

        product_index = product_names.index(selected_product)

        similarity_scores = list(
            enumerate(similarity_matrix[product_index])
        )

        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        recommendations = similarity_scores[1:6]

        st.success("Top 5 Recommended Products")

        for i, product in enumerate(recommendations, start=1):

            st.write(
                f"**{i}. {product_names[product[0]]}**"
            )
            
# BUSINESS INSIGHTS PAGE


elif page == "📈 Business Insights":

    st.title("📈 Business Dashboard")

    st.markdown("""
    This dashboard presents a quick overview of the project.
    """)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Customer Segments",
            "4"
        )

    with col2:
        st.metric(
            "Recommendation System",
            "Cosine Similarity"
        )

    with col3:
        st.metric(
            "ML Models",
            "3"
        )

    st.markdown("---")

    st.subheader("Project Highlights")

    st.success("""
✔ Customer Segmentation using KMeans Clustering

✔ Product Recommendation using Cosine Similarity

✔ Customer Behaviour Analysis using RFM Analysis

✔ Interactive Streamlit Dashboard

✔ Machine Learning Deployment Ready
""")

    st.markdown("---")

    st.subheader("Business Benefits")

    st.write("""
- Improve customer retention.

- Increase cross-selling opportunities.

- Identify premium customers.

- Target inactive customers.

- Improve marketing campaigns using customer segmentation.
""")

# ABOUT PROJECT PAGE


elif page == "ℹ️ About Project":

    st.title("ℹ️ About Project")

    st.markdown("---")

    st.header("📌 Project Overview")

    st.write("""
    This project focuses on analyzing customer purchasing behaviour using
    Machine Learning techniques. The customers are segmented based on
    **Recency, Frequency and Monetary (RFM)** values using K-Means Clustering.
    Additionally, a Product Recommendation System is developed using
    Cosine Similarity to recommend products similar to a selected product.
    """)

    st.markdown("---")

    st.header("📂 Dataset")

    st.write("""
    **Dataset Name:** Online Retail Dataset

    The dataset contains transactional records of an online retail store,
    including customer purchases, invoice details, products, quantity,
    prices and transaction dates.
    """)

    st.markdown("---")

    st.header("🤖 Machine Learning Models Used")

    st.write("""
    • K-Means Clustering

    • Agglomerative Clustering

    • DBSCAN Clustering

    • Cosine Similarity Recommendation System
    """)

    st.markdown("---")

    st.header("🛠️ Technologies Used")

    st.write("""
    • Python

    • Pandas

    • NumPy

    • Scikit-learn

    • Matplotlib

    • Seaborn

    • Streamlit

    • Pickle
    """)

    st.markdown("---")

    st.header("🎯 Project Objectives")

    st.write("""
    ✔ Understand customer purchasing behaviour.

    ✔ Segment customers into meaningful groups.

    ✔ Recommend similar products.

    ✔ Improve customer retention.

    ✔ Support data-driven business decisions.
    """)

    st.markdown("---")

    st.header("👨‍💻 Developed By")

    st.write("""
    **Aakaash S Nair**

    Customer Segmentation & Product Recommendation System

    Machine Learning | Unsupervised Learning | Streamlit Deployment
    """)

    st.markdown("---")

    st.success("Thank you for exploring this project! 🚀")
