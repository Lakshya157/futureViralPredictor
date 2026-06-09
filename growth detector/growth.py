import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os
from PIL import Image
import cv2
from deepface import DeepFace
from textblob import TextBlob
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import plotly.graph_objects as go

# ---------- Streamlit UI Setup ----------
st.set_page_config(page_title="Future Viral Predictor 🔮", layout="wide")
st.title("🔮 Future Viral Predictor + Live Channel Analysis")

# ---------- YouTube API Helper ----------
def get_youtube_stats(channel_id, api_key):
    url = f"https://www.googleapis.com/youtube/v3/channels?part=statistics&id={channel_id}&key={api_key}"
    try:
        res = requests.get(url).json()
        stats = res['items'][0]['statistics']
        return {
            "subscriber_count": int(stats['subscriberCount']),
            "total_views": int(stats['viewCount']),
        }
    except:
        return {"subscriber_count": 0, "total_views": 0}

# ---------- Image/Video Feature Extractor ----------
def extract_visual_features(uploaded_file, is_video=False):
    try:
        if is_video:
            with open("temp_video.mp4", "wb") as f:
                f.write(uploaded_file.read())
            cap = cv2.VideoCapture("temp_video.mp4")
            success, frame = cap.read()
            cap.release()
            if not success:
                return {}
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            image = Image.open(uploaded_file).convert("RGB")

        image_resized = image.resize((224, 224))
        img_array = np.array(image_resized)
        brightness = np.mean(img_array)
        contrast = img_array.std()
        try:
            analysis = DeepFace.analyze(img_array, actions=['emotion'], enforce_detection=False)
            emotion = analysis[0]['dominant_emotion']
        except:
            emotion = "neutral"

        return {
            "image_brightness": round(brightness, 2),
            "image_contrast": round(contrast, 2),
            "image_emotion": emotion.lower()
        }

    except:
        return {}

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    return "Positive" if polarity > 0.2 else "Negative" if polarity < -0.2 else "Neutral"

def show_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "#10b981"},
               'steps': [
                   {"range": [0, 25], "color": "#ef4444"},
                   {"range": [25, 50], "color": "#f59e0b"},
                   {"range": [50, 75], "color": "#3b82f6"},
                   {"range": [75, 100], "color": "#10b981"}]
               }
    ))
    fig.update_layout(height=250)
    st.plotly_chart(fig, use_container_width=True)

def suggest_tips(data):
    tips = []
    if data["upload_hour"].iloc[0] < 10 or data["upload_hour"].iloc[0] > 22:
        tips.append("⏰ Post between **6–9 PM** for more engagement.")
    if data["has_hook"].iloc[0] == 0:
        tips.append("🎣 Add a strong hook in the first 3 seconds.")
    if data["caption_sentiment"].iloc[0] == "Neutral":
        tips.append("💬 Make your caption more emotional or curious.")
    if data["trending_tags_used"].iloc[0] == 0:
        tips.append("📢 Use trending hashtags relevant to your niche.")
    if data["image_brightness"].iloc[0] < 100:
        tips.append("💡 Your thumbnail is too dark.")
    return tips

# ---------- Dataset + Model ----------
@st.cache_data
def load_models():
    df = pd.read_csv("dataset.csv") if os.path.exists("dataset.csv") else pd.DataFrame()
    clf = joblib.load("fame_clf.pkl") if os.path.exists("fame_clf.pkl") else None
    reg = joblib.load("fame_reg.pkl") if os.path.exists("fame_reg.pkl") else None
    return df, clf, reg

df_benchmark, clf, reg = load_models()

# ---------- UI Form ----------
with st.form("predict_form"):
    st.markdown("### 🎯 Enter Video Plan")
    title = st.text_input("Title")
    caption = st.text_area("Caption")
    hashtag_count = st.slider("Hashtag Count", 0, 30, 5)
    duration = st.slider("Video Duration (sec)", 5, 900, 60)
    upload_hour = st.slider("Upload Hour (0–23)", 0, 23, 18)
    day_of_week = st.selectbox("Day of Week", list(range(7)))
    video_format = st.selectbox("Video Format", ["Reel", "Short", "Long"])
    platform = st.selectbox("Platform", ["Instagram", "YouTube"])
    trending_tags = st.checkbox("Using Trending Hashtags?")
    niche_match = st.checkbox("Does this Match Niche?")
    hook = st.checkbox("Hook in First 3 Seconds?")
    freq = st.selectbox("Post Frequency", ["Daily", "Weekly", "Rare"])
    saturation = st.selectbox("Niche Saturation", ["Low", "Medium", "High"])
    avg_watch = st.slider("Expected Watch Time (sec)", 0, 600, 30)
    like_ratio = st.slider("Like Ratio", 0.0, 1.0, 0.1)
    comment_count = st.slider("Comment Count", 0, 1000, 20)
    share_count = st.slider("Share Count", 0, 2000, 50)
    save_ratio = st.slider("Save-to-View Ratio", 0.0, 1.0, 0.05)

    st.markdown("### 📡 Connect to Channel (Optional)")
    yt_id = st.text_input("YouTube Channel ID")
    yt_key = st.text_input("YouTube API Key", type="password")

    st.markdown("### 🖼️ Upload Thumbnail Image or Short Video")
    uploaded_file = st.file_uploader("Image/Video", type=["jpg", "jpeg", "png", "mp4", "mov"])

    submitted = st.form_submit_button("🔮 Predict Now")

# ---------- Prediction Logic ----------
if submitted:
    yt_data = get_youtube_stats(yt_id, yt_key) if yt_id and yt_key else {"subscriber_count": 0, "total_views": 0}
    image_feat = extract_visual_features(uploaded_file, is_video=uploaded_file.name.endswith(".mp4")) if uploaded_file else {}

    sentiment = get_sentiment(caption)
    input_data = pd.DataFrame([{
        "title_length": len(title),
        "hashtag_count": hashtag_count,
        "duration_seconds": duration,
        "upload_hour": upload_hour,
        "day_of_week": day_of_week,
        "video_format": video_format,
        "platform": platform,
        "view_count_24h": 0,
        "view_count_7d": yt_data['total_views']//30 if yt_data else 0,
        "like_ratio": like_ratio,
        "comment_count": comment_count,
        "share_count": share_count,
        "save_to_view_ratio": save_ratio,
        "trending_tags_used": int(trending_tags),
        "niche_match": int(niche_match),
        "caption_sentiment": sentiment,
        "has_hook": int(hook),
        "follower_count": yt_data['subscriber_count'],
        "follower_growth_30d": yt_data['subscriber_count']//10,
        "niche_saturation": saturation,
        "post_frequency": freq,
        "avg_watch_time_sec": avg_watch,
        "image_brightness": image_feat.get("image_brightness", 150),
        "image_contrast": image_feat.get("image_contrast", 50),
        "image_emotion": image_feat.get("image_emotion", "neutral")
    }])

    fame_score = reg.predict(input_data)[0]
    fame_label = clf.predict(input_data)[0]
    st.success(f"🎯 Predicted Fame Score: {fame_score:.2f} / 100")
    st.info(f"📢 Predicted Label: {fame_label}")
    show_gauge(fame_score)

    st.markdown("### 💡 Smart Suggestions")
    for tip in suggest_tips(input_data):
        st.warning(tip)

    st.markdown("---")
    st.markdown("### 📊 Compare with Viral Benchmarks")
    if not df_benchmark.empty:
        viral = df_benchmark[df_benchmark["fame_label"] == "Viral"]
        st.write(viral.describe().T[["mean", "50%"]].round(1))
