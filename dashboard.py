#!/usr/bin/env python3
"""
Streamer Pulse - Dashboard en Streamlit
Usage: streamlit run dashboard.py
"""

import os
import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime
from dotenv import load_dotenv

# Cargar API keys del .env
load_dotenv()
DEFAULT_YOUTUBE_API = os.getenv("YOUTUBE_API_KEY", "")
DEFAULT_OPENAI_API = os.getenv("OPENAI_API_KEY", "")

# === CONFIGURACIÓN DE PÁGINA ===
st.set_page_config(
    page_title="Streamer Pulse",
    page_icon="📊",
    layout="wide"
)

# === YOUTUBE API CLIENT ===
class YouTubeClient:
    """Cliente para YouTube Data API v3"""
    
    BASE_URL = "https://www.googleapis.com/youtube/v3"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def get_channel_id(self, channel_name: str) -> str:
        """Obtiene el ID del canal por nombre"""
        url = f"{self.BASE_URL}/channels"
        params = {
            "part": "id",
            "forHandle": f"@{channel_name}",
            "key": self.api_key
        }
        
        response = requests.get(url, params=params)
        data = response.json()
        
        if "items" in data and data["items"]:
            return data["items"][0]["id"]
        
        # Fallback: buscar por nombre
        params = {
            "part": "id,snippet",
            "q": channel_name,
            "type": "channel",
            "key": self.api_key
        }
        response = requests.get(url, params=params)
        data = response.json()
        
        if "items" in data and data["items"]:
            return data["items"][0]["id"]
        
        return None
    
    def get_channel_videos(self, channel_id: str, max_results: int = 50) -> list:
        """Obtiene videos del canal"""
        url = f"{self.BASE_URL}/search"
        params = {
            "part": "id,snippet",
            "channelId": channel_id,
            "order": "date",
            "maxResults": max_results,
            "type": "video",
            "key": self.api_key
        }
        
        videos = []
        response = requests.get(url, params=params)
        data = response.json()
        
        if "items" in data:
            for item in data["items"]:
                videos.append({
                    "video_id": item["id"]["videoId"],
                    "title": item["snippet"]["title"],
                    "published_at": item["snippet"]["publishedAt"],
                    "description": item["snippet"].get("description", "")
                })
        
        return videos
    
    def get_video_comments(self, video_id: str, max_comments: int = 100) -> list:
        """Obtiene comentarios de un video"""
        url = f"{self.BASE_URL}/commentThreads"
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(max_comments, 100),
            "order": "time",
            "key": self.api_key
        }
        
        comments = []
        
        while len(comments) < max_comments:
            response = requests.get(url, params=params)
            data = response.json()
            
            if "items" not in data:
                break
            
            for item in data["items"]:
                comment = item["snippet"]["topLevelComment"]["snippet"]
                comments.append({
                    "author": comment["authorDisplayName"],
                    "text": comment["textDisplay"],
                    "like_count": comment["likeCount"],
                    "published_at": comment["publishedAt"]
                })
                
                if len(comments) >= max_comments:
                    break
            
            if "nextPageToken" not in data:
                break
            
            params["pageToken"] = data["nextPageToken"]
        
        return comments


# === ANALIZADORES ===
class SentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
    
    def analyze_combined(self, text: str) -> dict:
        """Análisis combinado"""
        # TextBlob
        blob = TextBlob(text)
        tb_polarity = blob.sentiment.polarity
        
        # VADER
        vader_scores = self.vader.polarity_scores(text)
        vader_compound = vader_scores["compound"]
        
        # Promedio
        avg = (tb_polarity + vader_compound) / 2
        
        if avg > 0.1:
            label = "positive"
        elif avg < -0.1:
            label = "negative"
        else:
            label = "neutral"
        
        return {"polarity": avg, "label": label}


class HypeMeter:
    def __init__(self):
        self.hype_emotes = ["🔥", "❤️", "💯", "🚀", "⚡", "😂", "👏", "🎉", 
                           "LUL", "POG", "KEKW", "LMAO", "OMG", "WOW"]
    
    def count_emotes(self, text: str) -> int:
        count = 0
        text_upper = text.upper()
        for emote in self.hype_emotes:
            if emote.upper() in text_upper:
                count += 1
        return count
    
    def calculate_hype(self, comments: list) -> dict:
        if not comments:
            return {"hype_score": 0, "emote_count": 0, "avg_likes": 0}
        
        total_emotes = sum(self.count_emotes(c["text"]) for c in comments)
        total_likes = sum(c.get("like_count", 0) for c in comments)
        
        avg_emotes = total_emotes / len(comments)
        avg_likes = total_likes / len(comments)
        
        hype_score = min(100, (avg_emotes * 30) + (avg_likes / 10))
        
        return {
            "hype_score": round(hype_score, 2),
            "emote_count": total_emotes,
            "avg_likes": round(avg_likes, 2)
        }


class CollaborationClassifier:
    collab_keywords = ["collab", "colaboration", "colaboracion", "colabora",
                      " ft ", "feat.", "featuring", "con ", "vs "]
    
    def is_collaboration(self, title: str, description: str = "") -> bool:
        text = (title + " " + description).lower()
        for keyword in self.collab_keywords:
            if keyword.lower() in text:
                return True
        return False


class ToxicityAnalyzer:
    """Analiza toxicidad usando OpenAI Moderation API (gratis)"""
    
    def __init__(self, openai_key: str = None):
        self.openai_key = openai_key
    
    def analyze(self, texts: list) -> dict:
        """Usa OpenAI Moderation API - es 100% gratis"""
        if not self.openai_key:
            return {"error": "No API key", "toxic_count": 0, "toxic_percent": 0}
        
        url = "https://api.openai.com/v1/moderations"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json"
        }
        
        toxic_count = 0
        
        # OpenAI acepta hasta 32 textos por request
        for i in range(0, len(texts), 32):
            batch = texts[i:i+32]
            
            try:
                data = {"input": batch}
                response = requests.post(url, headers=headers, json=data, timeout=30)
                
                if response.status_code == 200:
                    results = response.json().get("results", [])
                    for result in results:
                        if result.get("flagged", False):
                            toxic_count += 1
            except Exception as e:
                continue
        
        return {
            "toxic_count": toxic_count,
            "toxic_percent": round(toxic_count / len(texts) * 100, 2) if texts else 0
        }


# === CACHE Y FUNCIONES ===
@st.cache_data(ttl=3600)
def analyze_channel(api_key: str, openai_key: str, channel: str, max_videos: int, max_comments: int):
    """Analiza el canal y retorna resultados"""
    
    yt = YouTubeClient(api_key)
    sentiment = SentimentAnalyzer()
    hype = HypeMeter()
    collab = CollaborationClassifier()
    toxicity = ToxicityAnalyzer(openai_key)
    
    # Obtener canal
    channel_id = yt.get_channel_id(channel)
    if not channel_id:
        return None, "Canal no encontrado"
    
    # Obtener videos
    videos = yt.get_channel_videos(channel_id, max_videos)
    
    results = []
    
    progress_bar = st.progress(0)
    
    for i, video in enumerate(videos):
        comments = yt.get_video_comments(video["video_id"], max_comments)
        
        # Sentiment
        sentiments = []
        for comment in comments:
            result = sentiment.analyze_combined(comment["text"])
            sentiments.append(result["label"])
        
        sentiment_dist = {
            "positive": sentiments.count("positive"),
            "neutral": sentiments.count("neutral"),
            "negative": sentiments.count("negative")
        }
        
        # Toxicity (OpenAI Moderation API - gratis)
        comment_texts = [c["text"] for c in comments]
        toxicity_data = toxicity.analyze(comment_texts)
        
        # Hype
        hype_data = hype.calculate_hype(comments)
        
        # Colaboración
        is_collab = collab.is_collaboration(video["title"], video.get("description", ""))
        
        results.append({
            "video_id": video["video_id"],
            "title": video["title"],
            "published_at": video["published_at"],
            "is_collaboration": "🤝 Collab" if is_collab else "📺 Solo",
            "comment_count": len(comments),
            "positive": sentiment_dist["positive"],
            "neutral": sentiment_dist["neutral"],
            "negative": sentiment_dist["negative"],
            "toxic_count": toxicity_data.get("toxic_count", 0),
            "toxic_percent": toxicity_data.get("toxic_percent", 0),
            "hype_score": hype_data["hype_score"],
            "emote_count": hype_data["emote_count"],
            "avg_likes": hype_data["avg_likes"]
        })
        
        progress_bar.progress((i + 1) / len(videos))
    
    return results, None


# === UI ===
def main():
    st.title("📊 Streamer Pulse")
    st.markdown("### Analizador de Sentiment, Toxicity y Hype")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuración")
        
        api_key = st.text_input("YouTube API Key", type="password", value=DEFAULT_YOUTUBE_API)
        openai_key = st.text_input("OpenAI API Key (optional)", type="password", value=DEFAULT_OPENAI_API)
        channel = st.text_input("Canal", value="VEGETTA777")
        max_videos = st.slider("Videos a analizar", 5, 50, 10)
        max_comments = st.slider("Comentarios por video", 20, 200, 100)
        
        analyze_btn = st.button("🔍 Analizar Canal", type="primary")
    
    # Main - Análisis automático al cargar si hay API key
    if api_key:
        # Usar session_state para caching
        if 'results' not in st.session_state or st.session_state.get('last_channel') != channel:
            with st.spinner("Analizando canal..."):
                results, error = analyze_channel(api_key, openai_key, channel, max_videos, max_comments)
            st.session_state['results'] = results
            st.session_state['error'] = error
            st.session_state['last_channel'] = channel
        
        results = st.session_state['results']
        error = st.session_state.get('error')
        
        if error:
            st.error(f"❌ {error}")
            return
        
        df = pd.DataFrame(results)
        
        # Métricas generales
        st.header("📈 Resumen General")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Videos Analizados", len(df))
        
        with col2:
            total_comments = df["comment_count"].sum()
            st.metric("Total Comentarios", f"{total_comments:,}")
        
        with col3:
            total_pos = df["positive"].sum()
            total_neg = df["negative"].sum()
            sentiment_score = (total_pos - total_neg) / (total_pos + total_neg + 0.01) * 100
            st.metric("Sentiment Score", f"{sentiment_score:.1f}%")
        
        with col4:
            avg_hype = df["hype_score"].mean()
            st.metric("Hype Promedio", f"{avg_hype:.1f}")
        
        with col5:
            total_toxic = df["toxic_count"].sum()
            toxic_percent = total_toxic / total_comments * 100 if total_comments > 0 else 0
            st.metric("Toxicidad", f"{toxic_percent:.1f}%", delta_color="inverse")
        
        # Comparativa Solo vs Collab
        st.header("🤝 Solo vs Colaboraciones")
        
        solo = df[df["is_collaboration"] == "📺 Solo"]
        collab = df[df["is_collaboration"] == "🤝 Collab"]
        
        if not solo.empty and not collab.empty:
            c1, c2 = st.columns(2)
            
            with c1:
                st.subheader("📺 Videos Solo")
                st.metric("Cantidad", len(solo))
                st.metric("Hype Promedio", f"{solo['hype_score'].mean():.1f}")
                st.metric("Sentiment", f"{(solo['positive'].sum() - solo['negative'].sum()) / (solo['positive'].sum() + solo['negative'].sum() + 1) * 100:.1f}%")
            
            with c2:
                st.subheader("🤝 Colaboraciones")
                st.metric("Cantidad", len(collab))
                st.metric("Hype Promedio", f"{collab['hype_score'].mean():.1f}")
                st.metric("Sentiment", f"{(collab['positive'].sum() - collab['negative'].sum()) / (collab['positive'].sum() + collab['negative'].sum() + 1) * 100:.1f}%")
        else:
            st.info("No hay suficientes datos para comparar. Intenta analizar más videos.")
        
        # Gráficos
        st.header("📊 Gráficos")
        
        tab1, tab2, tab3 = st.tabs(["Sentiment", "Hype", "Videos"])
        
        with tab1:
            # Sentiment por video
            chart_data = df[["title", "positive", "neutral", "negative"]].copy()
            chart_data["title"] = chart_data["title"].str[:30] + "..."
            chart_data = chart_data.set_index("title")
            
            st.bar_chart(chart_data)
            
            # Distribución total
            total_pos = df["positive"].sum()
            total_neu = df["neutral"].sum()
            total_neg = df["negative"].sum()
            
            st.subheader("Distribución General")
            
            # Pie chart con matplotlib
            fig, ax = plt.subplots()
            labels = ["Positivo", "Neutral", "Negativo"]
            sizes = [total_pos, total_neu, total_neg]
            colors = ["#4CAF50", "#FFC107", "#F44336"]
            ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
            st.pyplot(fig)
        
        with tab2:
            # Hype por video
            hype_chart = df[["title", "hype_score"]].copy()
            hype_chart["title"] = hype_chart["title"].str[:30] + "..."
            hype_chart = hype_chart.set_index("title")
            st.bar_chart(hype_chart)
            
            # Emotes
            st.subheader("Emotes Más Usados")
            total_emotes = df["emote_count"].sum()
            st.metric("Total Emotes", total_emotes)
        
        with tab3:
            # Tabla de videos
            st.dataframe(
                df[["title", "is_collaboration", "comment_count", "hype_score"]]
                .sort_values("hype_score", ascending=False)
                .head(20),
                use_container_width=True
            )
        
        # Raw data
        with st.expander("📋 Ver datos crudos"):
            st.dataframe(df)
    
    elif not analyze_btn:
        st.info("👈 Ingresa tu API key y haz clic en 'Analizar Canal' para comenzar")
        
        st.markdown("""
        ### ¿Cómo obtener tu API Key de YouTube?
        
        1. Ve a [Google Cloud Console](https://console.cloud.google.com/)
        2. Crea un nuevo proyecto
        3. Busca "YouTube Data API v3" y habilítalo
        4. Ve a Credenciales > Crear Credenciales > API Key
        5. Copia la key y pégala en el campo de la izquierda
        
        ⚠️ **Nota**: La API gratuita tiene un límite de 10,000 unidades/día
        """)


if __name__ == "__main__":
    main()
