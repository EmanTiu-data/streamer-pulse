#!/usr/bin/env python3
"""
Streamer Pulse - MVP
Analiza sentiment, toxicity y hype de comentarios de YouTube
Usage: python streamer_pulse.py --api-key TU_API_KEY --channel WERLYB
"""

import argparse
import os
from datetime import datetime
import pandas as pd
import requests
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# === CONFIGURACIÓN ===
#，你可以输入 YouTube API key aquí o usar --api-key
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# APIs de sentiment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # Opcional - para toxicity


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


# === ANALIZADORES DE SENTIMENT ===
class SentimentAnalyzer:
    """Analiza sentiment de texto"""
    
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
    
    def analyze_textblob(self, text: str) -> dict:
        """Análisis con TextBlob"""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 a 1
        
        if polarity > 0.1:
            label = "positive"
        elif polarity < -0.1:
            label = "negative"
        else:
            label = "neutral"
        
        return {
            "polarity": polarity,
            "subjectivity": blob.sentiment.subjectivity,
            "label": label
        }
    
    def analyze_vader(self, text: str) -> dict:
        """Análisis con VADER (mejor para redes sociales)"""
        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]
        
        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"
        
        return {
            "compound": compound,
            "pos": scores["pos"],
            "neg": scores["neg"],
            "neu": scores["neu"],
            "label": label
        }
    
    def analyze_combined(self, text: str) -> dict:
        """Análisis combinado de ambos métodos"""
        tb = self.analyze_textblob(text)
        vader = self.analyze_vader(text)
        
        # Promedio simple
        avg_polarity = (tb["polarity"] + vader["compound"]) / 2
        
        if avg_polarity > 0.1:
            label = "positive"
        elif avg_polarity < -0.1:
            label = "negative"
        else:
            label = "neutral"
        
        return {
            "polarity": avg_polarity,
            "label": label,
            "textblob": tb,
            "vader": vader
        }


# === TOXICITY DETECTOR ===
class ToxicityDetector:
    """Detecta toxicidad en comentarios"""
    
    def __init__(self, openai_key: str = None):
        self.openai_key = openai_key
    
    def analyze_openai(self, texts: list) -> list:
        """Usa OpenAI Moderation API (gratis hasta cierto volumen)"""
        if not self.openai_key:
            return [{"error": "No API key provided"}]
        
        url = "https://api.openai.com/v1/moderations"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json"
        }
        
        results = []
        
        # OpenAI acepta hasta 32 textos por request
        for i in range(0, len(texts), 32):
            batch = texts[i:i+32]
            
            data = {"input": batch}
            response = requests.post(url, headers=headers, json=data)
            
            if response.status_code == 200:
                data = response.json()
                for result in data.get("results", []):
                    flagged = result.get("flagged", False)
                    categories = result.get("categories", {})
                    
                    results.append({
                        "flagged": flagged,
                        "toxic": categories.get("harassment", False) or 
                                categories.get("hateSpeech", False) or
                                categories.get("threat", False),
                        "categories": categories
                    })
            else:
                results.append({"error": response.text})
        
        return results
    
    def analyze_keyword(self, text: str) -> dict:
        """Detección básica por keywords (fallback gratis)"""
        toxic_keywords = [
            "idiota", "estúpido", "basura", "odio", "mierda",
            "fuck", "shit", "idiot", "stupid", "hate", "die"
        ]
        
        text_lower = text.lower()
        found = [kw for kw in toxic_keywords if kw in text_lower]
        
        return {
            "flagged": len(found) > 0,
            "keywords": found,
            "method": "keyword"
        }


# === HYPE METER ===
class HypeMeter:
    """Calcula el 'hype' basado en velocidad de mensajes y emotes"""
    
    def __init__(self):
        self.hype_emotes = ["🔥", "❤️", "💯", "🚀", "⚡", "😂", "👏", "🎉", 
                           "LUL", "POG", "KEKW", "LMAO", "OMG", "WOW"]
    
    def count_emotes(self, text: str) -> int:
        """Cuenta emotes en el texto"""
        count = 0
        text_upper = text.upper()
        
        for emote in self.hype_emotes:
            if emote.upper() in text_upper:
                count += 1
        
        return count
    
    def calculate_hype(self, comments: list) -> dict:
        """Calcula métricas de hype"""
        if not comments:
            return {"hype_score": 0, "emote_count": 0, "avg_likes": 0}
        
        total_emotes = sum(self.count_emotes(c["text"]) for c in comments)
        total_likes = sum(c.get("like_count", 0) for c in comments)
        
        # Calcular velocidad aproximada (comentarios por hora)
        # Para esto necesitaríamos timestamps precisos
        
        # Score simple: (emotes + likes normalizados) / total comentarios
        avg_emotes = total_emotes / len(comments)
        avg_likes = total_likes / len(comments)
        
        # Hype score 0-100
        hype_score = min(100, (avg_emotes * 30) + (avg_likes / 10))
        
        return {
            "hype_score": round(hype_score, 2),
            "emote_count": total_emotes,
            "avg_emotes_per_comment": round(avg_emotes, 2),
            "total_likes": total_likes,
            "avg_likes_per_comment": round(avg_likes, 2),
            "comment_count": len(comments)
        }


# === CLASIFICADOR SOLO VS COLABORACIÓN ===
class CollaborationClassifier:
    """Determina si un video es colaboración o no"""
    
    collab_keywords = [
        "collab", "colaboration", "colaboracion", "colabora",
        " ft ", "feat.", "featuring", "con ", "vs ",
        "juego con", "jugando con", "amigo", "amigos"
    ]
    
    def is_collaboration(self, title: str, description: str = "") -> bool:
        """Detecta si es una colaboración"""
        text = (title + " " + description).lower()
        
        for keyword in self.collab_keywords:
            if keyword.lower() in text:
                return True
        
        return False


# === DASHBOARD ===
class Dashboard:
    """Genera el dashboard de resultados"""
    
    def __init__(self, sentiment_analyzer: SentimentAnalyzer, 
                 toxicity_detector: ToxicityDetector,
                 hype_meter: HypeMeter,
                 collab_classifier: CollaborationClassifier):
        self.sentiment = sentiment_analyzer
        self.toxicity = toxicity_detector
        self.hype = hype_meter
        self.collaboration = collab_classifier
    
    def analyze_video(self, video: dict, comments: list) -> dict:
        """Analiza un video completo"""
        
        # Sentiment
        sentiments = []
        for comment in comments:
            result = self.sentiment.analyze_combined(comment["text"])
            sentiments.append(result["label"])
        
        # Distribución de sentiment
        sentiment_dist = {
            "positive": sentiments.count("positive"),
            "neutral": sentiments.count("neutral"),
            "negative": sentiments.count("negative")
        }
        
        # Toxicity
        toxicity_results = []
        if self.toxicity.openai_key:
            texts = [c["text"] for c in comments[:100]]  # Limitar para API
            toxicity_results = self.toxicity.analyze_openai(texts)
        else:
            toxicity_results = [self.toxicity.analyze_keyword(c["text"]) 
                              for c in comments]
        
        toxic_count = sum(1 for t in toxicity_results 
                         if t.get("flagged", False))
        
        # Hype
        hype = self.hype.calculate_hype(comments)
        
        # Colaboración
        is_collab = self.collaboration.is_collaboration(
            video["title"], video.get("description", "")
        )
        
        return {
            "video_id": video["video_id"],
            "title": video["title"],
            "published_at": video["published_at"],
            "is_collaboration": is_collab,
            "comment_count": len(comments),
            "sentiment": sentiment_dist,
            "toxicity": {
                "toxic_count": toxic_count,
                "toxic_percentage": round(toxic_count / len(comments) * 100, 2) 
                                  if comments else 0
            },
            "hype": hype
        }
    
    def generate_report(self, results: list) -> str:
        """Genera un reporte textual"""
        
        # Separar por tipo
        solo = [r for r in results if not r["is_collaboration"]]
        collab = [r for r in results if r["is_collaboration"]]
        
        report = """
╔══════════════════════════════════════════════════════════════╗
║                    STREAMER PULSE REPORT                     ║
╚══════════════════════════════════════════════════════════════╝

"""
        
        # Solo videos
        if solo:
            total_comments = sum(r["comment_count"] for r in solo)
            total_toxic = sum(r["toxicity"]["toxic_count"] for r in solo)
            avg_hype = sum(r["hype"]["hype_score"] for r in solo) / len(solo)
            
            pos = sum(r["sentiment"]["positive"] for r in solo)
            neg = sum(r["sentiment"]["negative"] for r in solo)
            neu = sum(r["sentiment"]["neutral"] for r in solo)
            
            report += f"""
📺 VIDEOS SOLO: {len(solo)}
   └─ Comentarios: {total_comments}
   └─ Toxicidad: {total_toxic} ({total_toxic/total_comments*100:.1f}%)

   💚 Positivos: {pos} ({pos/total_comments*100:.1f}%)
   😐 Neutrales: {neu} ({neu/total_comments*100:.1f}%)
   💔 Negativos: {neg} ({neg/total_comments*100:.1f}%)
   
   🔥 Hype promedio: {avg_hype:.1f}/100
"""
        
        # Colaboraciones
        if collab:
            total_comments = sum(r["comment_count"] for r in collab)
            total_toxic = sum(r["toxicity"]["toxic_count"] for r in collab)
            avg_hype = sum(r["hype"]["hype_score"] for r in collab) / len(collab)
            
            pos = sum(r["sentiment"]["positive"] for r in collab)
            neg = sum(r["sentiment"]["negative"] for r in collab)
            neu = sum(r["sentiment"]["neutral"] for r in collab)
            
            report += f"""
🤝 COLABORACIONES: {len(collab)}
   └─ Comentarios: {total_comments}
   └─ Toxicidad: {total_toxic} ({total_toxic/total_comments*100:.1f}%)

   💚 Positivos: {pos} ({pos/total_comments*100:.1f}%)
   😐 Neutrales: {neu} ({neu/total_comments*100:.1f}%)
   💔 Negativos: {neg} ({neg/total_comments*100:.1f}%)
   
   🔥 Hype promedio: {avg_hype:.1f}/100
"""
        
        # Comparativa
        if solo and collab:
            solo_hype = sum(r["hype"]["hype_score"] for r in solo) / len(solo)
            collab_hype = sum(r["hype"]["hype_score"] for r in collab) / len(collab)
            
            diff = collab_hype - solo_hype
            report += f"""
📊 COMPARATIVA:
   └─ {'Colaboraciones' if diff > 0 else 'Videos solo'} tienen más hype ({abs(diff):.1f}% más)
"""
        
        report += """
═══════════════════════════════════════════════════════════════
"""
        
        return report


# === MAIN ===
def main():
    parser = argparse.ArgumentParser(description="Streamer Pulse - YouTube Sentiment Analyzer")
    parser.add_argument("--api-key", default=YOUTUBE_API_KEY, help="YouTube Data API Key")
    parser.add_argument("--openai-key", default=OPENAI_API_KEY, help="OpenAI API Key (optional)")
    parser.add_argument("--channel", default="werlyb", help="Channel name")
    parser.add_argument("--max-videos", type=int, default=10, help="Max videos to analyze")
    parser.add_argument("--max-comments", type=int, default=100, help="Max comments per video")
    
    args = parser.parse_args()
    
    if not args.api_key:
        print("❌ Necesitas provide tu YouTube API key")
        print("   Usage: python streamer_pulse.py --api-key TU_API_KEY --channel werlyb")
        return
    
    print(f"🔍 Buscando canal: {args.channel}")
    
    # Inicializar clientes
    yt = YouTubeClient(args.api_key)
    sentiment = SentimentAnalyzer()
    toxicity = ToxicityDetector(args.openai_key)
    hype = HypeMeter()
    collab = CollaborationClassifier()
    dashboard = Dashboard(sentiment, toxicity, hype, collab)
    
    # Obtener ID del canal
    channel_id = yt.get_channel_id(args.channel)
    if not channel_id:
        print(f"❌ No se encontró el canal '{args.channel}'")
        return
    
    print(f"✅ Canal encontrado: {channel_id}")
    print(f"📥 Obteniendo videos...")
    
    # Obtener videos
    videos = yt.get_channel_videos(channel_id, args.max_videos)
    print(f"   Videos obtenidos: {len(videos)}")
    
    if not videos:
        print("❌ No se pudieron obtener videos")
        return
    
    # Analizar cada video
    results = []
    for i, video in enumerate(videos):
        print(f"   Analizando video {i+1}/{len(videos)}: {video['title'][:40]}...")
        
        comments = yt.get_video_comments(video["video_id"], args.max_comments)
        
        result = dashboard.analyze_video(video, comments)
        results.append(result)
    
    # Generar reporte
    report = dashboard.generate_report(results)
    print(report)
    
    # Guardar CSV
    df = pd.DataFrame(results)
    output_file = f"streamer_pulse_{args.channel}_{datetime.now().strftime('%Y%m%d')}.csv"
    df.to_csv(output_file, index=False)
    print(f"💾 Datos guardados en: {output_file}")


if __name__ == "__main__":
    main()
