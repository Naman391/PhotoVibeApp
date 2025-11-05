import os
import io
import time
import random
from flask import Flask, request, redirect, url_for, jsonify
from dotenv import load_dotenv
from urllib.parse import urlencode
from flask_cors import CORS
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np
from PIL import Image

# --- Load .env file ---
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path=dotenv_path)

# --- App Setup ---
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://127.0.0.1:8501"}})
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev_secret')
FRONTEND_URL = 'http://127.0.0.1:8501'

# --- Spotify Config ---
SCOPE = 'user-library-read playlist-read-private user-read-email user-read-private'

def get_spotify_oauth():
    return SpotifyOAuth(
        client_id=os.getenv('SPOTIPY_CLIENT_ID'),
        client_secret=os.getenv('SPOTIPY_CLIENT_SECRET'),
        redirect_uri=os.getenv('SPOTIPY_REDIRECT_URI'),
        scope=SCOPE,
        cache_path=None
    )

# --- Model Loading ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device)
clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

# Global flag to track if audio features work
AUDIO_FEATURES_AVAILABLE = None

# --- Helper: Get Spotipy client from Bearer Token ---
def get_spotify_client_from_header():
    """Creates a Spotipy client by reading the Authorization header."""
    auth_header = request.headers.get('Authorization')
    
    if not auth_header:
        raise Exception("Authorization header missing")
    
    if auth_header.startswith('Bearer '):
        token = auth_header.split(" ", 1)[1]
    else:
        token = auth_header
    
    if not token:
        raise Exception("Bearer token missing")
    
    return spotipy.Spotify(auth=token)

# --- Spotify Auth Routes ---
@app.route('/login')
def login():
    sp_oauth = get_spotify_oauth()
    auth_url = sp_oauth.get_authorize_url()
    return redirect(auth_url)

@app.route('/callback')
def callback():
    sp_oauth = get_spotify_oauth()
    code = request.args.get('code')
    
    if not code:
        return jsonify({'error': 'No authorization code received'}), 400
    
    try:
        token_info = sp_oauth.get_access_token(code, as_dict=True, check_cache=False)
        
        sp = spotipy.Spotify(auth=token_info['access_token'])
        try:
            user = sp.current_user()
            print(f"[DEBUG] Token verified for user: {user.get('display_name')}")
        except Exception as e:
            print(f"[ERROR] Token verification failed: {e}")
            return jsonify({'error': 'Token verification failed', 'msg': str(e)}), 500
        
        params = {
            "access_token": token_info['access_token'],
            "refresh_token": token_info.get('refresh_token', ''),
            "expires_at": token_info.get('expires_at', int(time.time()) + 3600)
        }
        
        redirect_url = f"{FRONTEND_URL}/?{urlencode(params)}"
        return redirect(redirect_url)
        
    except Exception as e:
        print(f"[ERROR] Callback failed: {e}")
        return jsonify({'error': 'callback_failed', 'msg': str(e)}), 500

# --- Refresh Token Endpoint ---
@app.route('/refresh', methods=['POST'])
def refresh_token():
    """Refresh Spotify access token using the refresh token."""
    data = request.get_json()
    refresh_token = data.get('refresh_token')

    if not refresh_token:
        return jsonify({'error': 'missing_refresh_token'}), 400
    
    try:
        sp_oauth = get_spotify_oauth()
        new_token_info = sp_oauth.refresh_access_token(refresh_token)
        
        return jsonify({
            'access_token': new_token_info['access_token'],
            'refresh_token': new_token_info.get('refresh_token', refresh_token),
            'expires_at': new_token_info.get('expires_at', int(time.time()) + 3600)
        })
    except Exception as e:
        print(f"[ERROR] Refresh failed: {e}")
        return jsonify({'error': 'refresh_failed', 'msg': str(e)}), 401

# --- Audio Features (with fallback) ---
AUDIO_FEATURE_KEYS = ['danceability', 'energy', 'valence', 'tempo', 'acousticness', 'instrumentalness']

def try_get_audio_features(sp, track_ids):
    """Try to get audio features, return None if not available."""
    global AUDIO_FEATURES_AVAILABLE
    
    if AUDIO_FEATURES_AVAILABLE == False:
        return None
    
    try:
        features = sp.audio_features(track_ids)
        if features and features[0]:
            AUDIO_FEATURES_AVAILABLE = True
            return features
        else:
            AUDIO_FEATURES_AVAILABLE = False
            return None
    except Exception as e:
        if '403' in str(e):
            print("[INFO] Audio features not available (403 error). Using fallback method.")
            AUDIO_FEATURES_AVAILABLE = False
        return None

def audio_features_to_vector(feat):
    v = [feat.get(k, 0) or 0 for k in AUDIO_FEATURE_KEYS]
    v[3] = v[3] / 200.0
    return np.array(v, dtype=np.float32)

def image_to_embedding(pil_image):
    inputs = clip_processor(images=pil_image, return_tensors='pt').to(device)
    with torch.no_grad():
        img_emb = clip_model.get_image_features(**inputs)
    img_emb = img_emb.cpu().numpy()[0]
    img_emb = img_emb / np.linalg.norm(img_emb)
    return img_emb

PROJECTION_MATRIX = None
def project_image_to_audio_space(img_emb, target_dim=6):
    global PROJECTION_MATRIX
    if PROJECTION_MATRIX is None:
        rng = np.random.RandomState(42)
        PROJECTION_MATRIX = rng.normal(scale=0.5, size=(img_emb.shape[0], target_dim)).astype(np.float32)
    audio_like = img_emb.dot(PROJECTION_MATRIX)
    if np.linalg.norm(audio_like) > 0:
        audio_like = audio_like / np.linalg.norm(audio_like)
    return audio_like

# --- Image Analysis (Fallback Method) ---
def analyze_image_mood(pil_image):
    """Analyze image and return mood keywords using CLIP."""
    mood_labels = [
        "energetic and upbeat",
        "calm and relaxing",
        "happy and cheerful",
        "sad and melancholic",
        "dark and intense",
        "romantic",
        "party and dance",
        "peaceful"
    ]
    
    inputs = clip_processor(
        text=mood_labels,
        images=pil_image,
        return_tensors="pt",
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1)
    
    top_indices = torch.topk(probs[0], k=3).indices.cpu().numpy()
    top_moods = [mood_labels[i] for i in top_indices]
    
    return top_moods

# --- Track Fetching ---
def fetch_tracks_with_audio_features(sp, source_type, playlist_id=None):
    """Fetch tracks and try to attach audio features."""
    # Fetch tracks
    if source_type == 'playlist':
        results = sp.playlist_tracks(playlist_id, limit=50)
    else:
        results = sp.current_user_saved_tracks(limit=50)
    
    tracks = []
    for item in results['items']:
        t = item['track']
        if t and t['id']:
            tracks.append(t)
    
    print(f"[DEBUG] Fetched {len(tracks)} tracks")
    
    if not tracks:
        return []
    
    # Try to get audio features
    track_ids = [t['id'] for t in tracks]
    audio_features = try_get_audio_features(sp, track_ids[:50])  # Test with first 50
    
    if audio_features:
        print("[INFO] ✅ Audio features available! Using advanced recommendations.")
        # Attach features to tracks
        feat_dict = {f['id']: f for f in audio_features if f}
        tracks_with_features = []
        for t in tracks:
            if t['id'] in feat_dict:
                t['audio_features'] = feat_dict[t['id']]
                tracks_with_features.append(t)
        return tracks_with_features
    else:
        print("[INFO] ⚠️  Audio features NOT available. Using mood-based recommendations.")
        return tracks

def recommend_with_audio_features(tracks, img_emb):
    """Advanced recommendation using audio features."""
    img_audio_like = project_image_to_audio_space(img_emb, target_dim=len(AUDIO_FEATURE_KEYS))
    
    candidates = []
    for t in tracks:
        avec = audio_features_to_vector(t['audio_features'])
        if np.linalg.norm(avec) == 0:
            continue
        avec = avec / np.linalg.norm(avec)
        sim = float(np.dot(img_audio_like, avec))
        candidates.append({'track': t, 'sim': sim})
    
    candidates = sorted(candidates, key=lambda x: x['sim'], reverse=True)[:4]
    return candidates

def recommend_with_moods(tracks, moods):
    """Fallback recommendation using mood matching."""
    mood_keywords = set()
    for mood in moods:
        mood_keywords.update(mood.lower().split())
    mood_keywords = mood_keywords - {'and', 'the', 'a', 'an'}
    
    scored_tracks = []
    for track in tracks:
        score = 0
        track_text = (
            track['name'].lower() + ' ' +
            ' '.join([a['name'].lower() for a in track['artists']])
        )
        
        for keyword in mood_keywords:
            if keyword in track_text:
                score += 2
        
        score += random.random()
        scored_tracks.append({'track': track, 'sim': score})
    
    scored_tracks.sort(key=lambda x: x['sim'], reverse=True)
    
    if not scored_tracks or max(st['sim'] for st in scored_tracks) < 1.5:
        random.shuffle(scored_tracks)
    
    return scored_tracks[:4]

# --- API Endpoints ---
@app.route('/me')
def get_user_profile():
    try:
        sp = get_spotify_client_from_header()
        user = sp.current_user()
        return jsonify({
            'display_name': user['display_name'],
            'email': user.get('email', ''),
            'id': user['id']
        })
    except Exception as e:
        return jsonify({'error': 'auth_failed', 'msg': str(e)}), 401

@app.route('/playlists')
def get_user_playlists():
    try:
        sp = get_spotify_client_from_header()
        user_id = sp.current_user()['id']
        playlists_results = sp.current_user_playlists(limit=50)
        playlists = []
        for p in playlists_results['items']:
            if p['owner']['id'] == user_id:
                playlists.append({'id': p['id'], 'name': p['name']})
        return jsonify(playlists)
    except Exception as e:
        return jsonify({'error': 'auth_failed', 'msg': str(e)}), 401

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        sp = get_spotify_client_from_header()
    except Exception as e:
        return jsonify({'error': 'auth_failed', 'msg': str(e)}), 401

    if 'file' not in request.files:
        return jsonify({'error': 'no_file'}), 400

    file = request.files['file']
    try:
        pil_image = Image.open(file.stream).convert('RGB')
    except Exception as e:
        return jsonify({'error': 'invalid_image', 'msg': str(e)}), 400

    source_type = request.form.get('source_type', 'saved')
    playlist_id = request.form.get('playlist_id')
    
    try:
        # Fetch tracks (will try audio features automatically)
        tracks = fetch_tracks_with_audio_features(sp, source_type, playlist_id)
        
        if not tracks:
            return jsonify({'error': 'no_tracks_found', 'msg': 'No songs found.'}), 404

        # Generate image embedding
        img_emb = image_to_embedding(pil_image)
        
        # Choose recommendation method based on audio features availability
        if tracks and 'audio_features' in tracks[0]:
            # Use advanced method
            print("[DEBUG] Using audio features method")
            candidates = recommend_with_audio_features(tracks, img_emb)
            method = "audio_features"
        else:
            # Use fallback method
            print("[DEBUG] Using mood-based method")
            moods = analyze_image_mood(pil_image)
            candidates = recommend_with_moods(tracks, moods)
            method = "mood_based"
        
        # Format output
        out = []
        for c in candidates:
            t = c['track']
            out.append({
                'id': t['id'],
                'name': t['name'],
                'artists': [a['name'] for a in t['artists']],
                'album': t['album']['name'],
                'album_art': t['album']['images'][0]['url'] if t['album']['images'] else None,
                'spotify_url': t['external_urls']['spotify'],
                'similarity': c['sim']
            })

        return jsonify({
            'recommendations': out,
            'method': method,
            'audio_features_available': AUDIO_FEATURES_AVAILABLE
        })
        
    except Exception as e:
        print(f"[ERROR] Recommendation failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'processing_failed', 'msg': str(e)}), 500

# --- Run App ---
if __name__ == '__main__':
    print("[INFO] Starting Flask backend...")
    print(f"[INFO] Spotify Client ID: {os.getenv('SPOTIPY_CLIENT_ID', 'NOT SET')[:20]}...")
    print("[INFO] Will automatically detect if audio features are available")
    app.run(debug=True, port=5000, host='127.0.0.1')