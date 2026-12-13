import re
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestCentroid

# Page Configuration
st.set_page_config(
    page_title="Pakistan Social Audience & Campaign Intelligence Engine",
    page_icon="📊",
    layout="wide"
)

# Load Processed Data
@st.cache_data
def load_data():
    posts = pd.read_csv("table_a_posts_final.csv")
    comments = pd.read_csv("clustered_comments.csv")
    recs = pd.read_csv("marketing_recommendations.csv")
    return posts, comments, recs

posts_df, comments_df, recs_df = load_data()

# Live Comment Classifier (Trained on K-Means Cluster Centroids)
@st.cache_resource
def build_live_classifier(df):
    vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vec.fit_transform(df["clean_text"].fillna(""))
    clf = NearestCentroid()
    clf.fit(X, df["topic"])
    return vec, clf

vectorizer, live_clf = build_live_classifier(comments_df)

def normalize_text(text):
    t = str(text).lower().strip()
    t_clean = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    tokens = [t_clean]
    if any(k in t_clean for k in ["price", "pp", "qeemat", "kitne ka", "inbox", "قیمت", "کتنے"]):
        tokens.append("topic_price_inquiry")
    if any(k in t_clean for k in ["available", "karachi", "lahore", "islamabad", "outlet", "store", "stock", "دستیاب", "کراچی"]):
        tokens.append("topic_availability_stock")
    if any(k in t_clean for k in ["delivery", "din", "ordered", "waiting", "cod", "parcel", "order", "ڈیلیوری"]):
        tokens.append("topic_delivery_tracking")
    if any(k in t_clean for k in ["discount", "sale", "off", "promo", "11 11", "12 12", "ڈسکاؤنٹ"]):
        tokens.append("topic_discount_seeker")
    if any(k in t_clean for k in ["fabric", "dupatta", "chiffon", "organza", "lawn", "cotton", "kapra", "colour", "length", "chest", "measurement", "کپڑے", "کوالٹی"]) or ("size" in t_clean and "available" not in t_clean):
        tokens.append("topic_fabric_sizing")
    if any(k in t_clean for k in ["beautiful", "dress", "excited", "mashaallah", "pyara", "best", "buy", "link", "خوبصورت", "ڈیزائن"]):
        tokens.append("topic_appreciation_buy")
    return " ".join(tokens)

# Sidebar Filters
st.sidebar.header("Campaign & Brand Filters")
selected_brands = st.sidebar.multiselect(
    "Select Brand(s)",
    options=sorted(posts_df["brand"].unique()),
    default=sorted(posts_df["brand"].unique())
)
selected_platforms = st.sidebar.multiselect(
    "Select Platform(s)",
    options=sorted(posts_df["platform"].unique()),
    default=sorted(posts_df["platform"].unique())
)
selected_campaigns = st.sidebar.multiselect(
    "Select Campaign(s)",
    options=sorted(posts_df["campaign"].unique()),
    default=sorted(posts_df["campaign"].unique())
)

filtered_posts = posts_df[
    (posts_df["brand"].isin(selected_brands)) &
    (posts_df["platform"].isin(selected_platforms)) &
    (posts_df["campaign"].isin(selected_campaigns))
]
filtered_comments = comments_df[comments_df["post_id"].isin(filtered_posts["post_id"])]

# Header & KPIs
st.title("Pakistan Social Audience & Campaign Intelligence Engine")
st.caption("Clustering-Based Big Data Analytics for Pakistani Fashion & Lawn Campaigns (English, Roman Urdu & Urdu)")

if filtered_posts.empty:
    st.warning("No posts match the selected filters. Please select at least one brand, platform, and campaign.")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Posts Analyzed", f"{len(filtered_posts):,}")
col2.metric("Total Comments Clustered", f"{len(filtered_comments):,}")
col3.metric("Avg Likes / Post", f"{int(filtered_posts['likes'].mean()):,}")
col4.metric("Avg Engagement Rate", f"{filtered_posts['engagement_rate'].mean():.2f}%")
col5.metric("Unusual Posts Flagged", f"{(filtered_posts['anomaly_flag'] == -1).sum()}")

st.divider()

# Tabs for the 5 Marketing Questions
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Content & Campaign Attention",
    "2 & 4. Audience Clusters & Needs",
    "3. Unusual / Anomaly Patterns",
    "5. Marketing Action Plan"
])

# TAB 1: Question 1
with tab1:
    st.subheader("Which Content & Campaigns Attract Attention?")
    c1, c2 = st.columns(2)
    
    content_perf = filtered_posts.groupby("content_type", as_index=False).agg(
        avg_likes=("likes", "mean"),
        avg_comments=("comments_count", "mean"),
        avg_shares=("shares", "mean"),
        avg_views=("views", "mean"),
        avg_engagement_rate=("engagement_rate", "mean")
    ).round(1).sort_values(by="avg_likes", ascending=False)
    
    with c1:
        fig_content = px.bar(
            content_perf,
            x="content_type",
            y="avg_likes",
            color="content_type",
            text="avg_likes",
            title="Average Likes by Content Type"
        )
        fig_content.update_layout(showlegend=False)
        st.plotly_chart(fig_content, use_container_width=True)
        
    camp_perf = filtered_posts.groupby("campaign", as_index=False).agg(
        avg_likes=("likes", "mean"),
        avg_views=("views", "mean"),
        avg_engagement_rate=("engagement_rate", "mean")
    ).round(1).sort_values(by="avg_likes", ascending=False)
    
    with c2:
        fig_camp = px.bar(
            camp_perf,
            x="campaign",
            y="avg_views",
            color="campaign",
            text="avg_views",
            title="Average Views by Campaign (Eid, 11.11, 12.12)"
        )
        fig_camp.update_layout(showlegend=False)
        st.plotly_chart(fig_camp, use_container_width=True)
        
    st.dataframe(content_perf, use_container_width=True, hide_index=True)

# TAB 2: Questions 2 & 4
with tab2:
    st.subheader("What Does the Audience Want & Which Segments Should We Address?")
    c1, c2 = st.columns(2)
    
    topic_dist = filtered_comments.groupby(["topic", "audience_segment"], as_index=False).agg(
        comment_count=("comment_id", "count")
    ).sort_values(by="comment_count", ascending=False)
    
    with c1:
        fig_topics = px.pie(
            topic_dist,
            names="topic",
            values="comment_count",
            hole=0.4,
            title="K-Means Comment Topic Clusters"
        )
        st.plotly_chart(fig_topics, use_container_width=True)
        
    with c2:
        lang_intent = filtered_comments.groupby(["language_type", "purchase_intent"], as_index=False).size()
        fig_lang = px.bar(
            lang_intent,
            x="language_type",
            y="size",
            color="purchase_intent",
            barmode="group",
            title="Language Distribution & Purchase Intent"
        )
        st.plotly_chart(fig_lang, use_container_width=True)
        
    st.markdown("**Audience Segments Overview**")
    st.dataframe(topic_dist, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.markdown("**Live Interactive Test: Test Any Customer Comment (English / Roman Urdu / Urdu)**")
    user_comment = st.text_input(
        "Type a sample comment to classify into an audience cluster:",
        value="Price bohat zyada hai, 12.12 sale mein discount milega?"
    )
    if user_comment:
        cleaned = normalize_text(user_comment)
        pred_topic = live_clf.predict(vectorizer.transform([cleaned]))[0]
        st.success(f"Detected Audience Cluster: **{pred_topic}**")

# TAB 3: Question 3
with tab3:
    st.subheader("Which Marketing Patterns Are Unusual? (Isolation Forest Anomaly Detection)")
    fig_anom = px.scatter(
        filtered_posts,
        x="likes",
        y="comments_count",
        color="pattern_type",
        hover_data=["post_id", "brand", "platform", "content_type", "campaign", "dominant_topic"],
        title="Engagement Anomaly Map: Likes vs. Comments Count"
    )
    st.plotly_chart(fig_anom, use_container_width=True)
    
    unusual_only = filtered_posts[filtered_posts["anomaly_flag"] == -1].sort_values(by="anomaly_score")
    st.markdown(f"**Flagged Unusual Posts ({len(unusual_only)} posts requiring marketing investigation):**")
    st.dataframe(
        unusual_only[[
            "post_id", "brand", "platform", "content_type", "campaign",
            "likes", "comments_count", "likes_vs_peer_ratio", "neg_comment_ratio",
            "dominant_topic", "pattern_type"
        ]],
        use_container_width=True,
        hide_index=True
    )

# TAB 4: Question 5
with tab4:
    st.subheader("What Should the Marketing Team Do Next?")
    for _, row in recs_df.iterrows():
        with st.container(border=True):
            st.markdown(f"### {row['category']}")
            st.markdown(f"**Data Evidence:** {row['evidence_from_data']}")
            st.markdown(f"**Recommended Action:** {row['recommended_action']}")
            st.info(f"**Expected Business Impact:** {row['expected_impact']}")

# Data Provenance Footer
with st.expander("Data Provenance & Methodology Notes"):
    st.write(
        "Category: Women's Lawn Suits (Sapphire, Khaadi, Gul Ahmed benchmark patterns). "
        "Provenance: Simulated benchmark dataset modeled on Pakistani social engagement patterns "
        "(Collection Date: 2026-11-30). Clustering: TF-IDF + K-Means (k=6). "
        "Anomaly Detection: Isolation Forest on peer-normalized engagement ratios."
    )
