import streamlit as st
import requests
import time

# -------------------------
# CONFIG
# -------------------------
BACKEND_URL = 'http://127.0.0.1:5000'
LOGIN_URL = f'{BACKEND_URL}/login'
CHECK_AUTH_URL = f'{BACKEND_URL}/me'
PLAYLISTS_URL = f'{BACKEND_URL}/playlists'
REFRESH_URL = f'{BACKEND_URL}/refresh'

st.set_page_config(page_title="PhotoVibe 🎵", page_icon="📸")
st.title('PhotoVibe 📸 → 🎵')
st.caption("Upload a photo and get Spotify song recommendations that match its vibe.")

# -------------------------
# SESSION STATE INIT
# -------------------------
for key, default in {
    'access_token': None,
    'refresh_token': None,
    'expires_at': 0,
    'user_name': None,
    'playlists': [],
    'source_type': 'My Saved Songs',
    'selected_playlist': None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# -------------------------
# TOKEN PARSING FROM URL (MUST HAPPEN FIRST!)
# -------------------------
query_params = st.query_params

if "access_token" in query_params and not st.session_state.access_token:
    try:
        # Fixed: query_params returns single values, not lists
        st.session_state.access_token = query_params.get("access_token")
        st.session_state.refresh_token = query_params.get("refresh_token")
        expires_at_str = query_params.get("expires_at", "0")
        st.session_state.expires_at = float(expires_at_str) if expires_at_str else time.time() + 3600
        
        # Clear the URL parameters
        st.query_params.clear()
        
        st.success("✅ Spotify login successful! Loading your profile...")
        time.sleep(1)  # Brief pause to show success message
        st.rerun()  # Rerun to check auth and load profile
        
    except Exception as e:
        st.error(f"❌ Failed to parse login tokens: {e}")
        st.write("Debug info:", dict(query_params))

# -------------------------
# TOKEN HANDLING FUNCTIONS
# -------------------------
def get_auth_headers():
    """Return authorization headers or None if not logged in."""
    if not st.session_state.access_token:
        return None

    # Check expiry (Spotify tokens last ~3600s)
    current_time = time.time()
    if st.session_state.expires_at and current_time > st.session_state.expires_at - 60:
        if not refresh_token():
            return None

    return {'Authorization': f'Bearer {st.session_state.access_token}'}

def refresh_token():
    """Refresh access token using backend /refresh endpoint."""
    if not st.session_state.refresh_token:
        st.warning("No refresh token available. Please log in again.")
        return False

    try:
        r = requests.post(REFRESH_URL, json={"refresh_token": st.session_state.refresh_token})
        if r.status_code == 200:
            data = r.json()
            st.session_state.access_token = data['access_token']
            # Update refresh token if a new one is provided
            if 'refresh_token' in data:
                st.session_state.refresh_token = data['refresh_token']
            st.session_state.expires_at = data.get('expires_at', time.time() + 3600)
            st.toast("🔄 Token refreshed", icon="✅")
            return True
        else:
            st.error("Failed to refresh token. Please log in again.")
            st.session_state.access_token = None
            st.session_state.refresh_token = None
            return False
    except Exception as e:
        st.error(f"Could not refresh token: {e}")
        return False

# -------------------------
# AUTH CHECK FUNCTION
# -------------------------
def check_auth_status():
    """Ping backend to verify user token and fetch playlists."""
    headers = get_auth_headers()
    if not headers:
        return False

    try:
        r = requests.get(CHECK_AUTH_URL, headers=headers, timeout=5)
        if r.status_code == 200:
            data = r.json()
            st.session_state.user_name = data.get('display_name', 'User')

            # Fetch playlists
            r_playlists = requests.get(PLAYLISTS_URL, headers=headers, timeout=5)
            if r_playlists.status_code == 200:
                st.session_state.playlists = r_playlists.json()
            return True
        else:
            st.session_state.user_name = None
            st.session_state.access_token = None
            return False
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Could not connect to backend. Make sure it's running on http://127.0.0.1:5000")
        return False
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        st.session_state.user_name = None
        return False

# -------------------------
# AUTH LOGIC - Only check if we have a token but no user name
# -------------------------
if st.session_state.access_token and not st.session_state.user_name:
    with st.spinner("Loading your Spotify profile..."):
        check_auth_status()

# -------------------------
# UI SECTIONS
# -------------------------
if not st.session_state.user_name:
    # --- LOGIN VIEW ---
    st.markdown("Get Spotify song recommendations based on the vibe of your photo.")
    st.subheader("Please log in to continue")
    st.markdown(
        f"""
        <a href="{LOGIN_URL}" target="_self"
        style="display:inline-block;padding:12px 20px;background-color:#1DB954;color:white;
        text-decoration:none;border-radius:50px;font-weight:bold;">🎵 Log in with Spotify</a>
        """,
        unsafe_allow_html=True
    )
    
    # Debug info (remove in production)
    with st.expander("🔧 Debug Info"):
        st.write("Access Token:", "✅ Present" if st.session_state.access_token else "❌ Missing")
        st.write("Refresh Token:", "✅ Present" if st.session_state.refresh_token else "❌ Missing")
        if st.session_state.expires_at:
            remaining = st.session_state.expires_at - time.time()
            st.write(f"Token expires in: {max(0, int(remaining))} seconds")

else:
    # --- MAIN APP VIEW ---
    st.success(f"Welcome, {st.session_state.user_name}! 🎶")
    st.markdown("Select your music source and upload a photo to get vibe-based song matches.")

    # --- SOURCE SELECTION ---
    st.session_state.source_type = st.radio(
        "Choose music source:",
        ('My Saved Songs', 'From a Playlist'),
        key='source_radio'
    )

    playlist_options = {}
    if st.session_state.source_type == 'From a Playlist':
        if not st.session_state.playlists:
            st.warning("Could not find any playlists. Defaulting to Saved Songs.")
            st.session_state.source_type = 'My Saved Songs'
        else:
            playlist_names = [p['name'] for p in st.session_state.playlists]
            playlist_options = {p['name']: p['id'] for p in st.session_state.playlists}
            selected_playlist_name = st.selectbox("Select a playlist:", playlist_names)
            st.session_state.selected_playlist = playlist_options.get(selected_playlist_name)

    # --- PHOTO UPLOAD ---
    uploaded_file = st.file_uploader('Upload a photo', type=['jpg','jpeg','png'])
    if uploaded_file:
        st.image(uploaded_file, caption='Your Uploaded Photo', use_container_width=True)

        if st.button('🎧 Recommend Songs'):
            headers = get_auth_headers()
            if not headers:
                st.error("Session expired. Please refresh and log in again.")
                st.session_state.user_name = None
                st.rerun()

            # Prepare form data
            form_data = {}
            if st.session_state.source_type == 'From a Playlist':
                if not st.session_state.selected_playlist:
                    st.error("Please select a valid playlist first.")
                    st.stop()
                form_data['source_type'] = 'playlist'
                form_data['playlist_id'] = st.session_state.selected_playlist
            else:
                form_data['source_type'] = 'saved'

            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

            with st.spinner('Analyzing your photo\'s vibe... 🎨'):
                try:
                    r = requests.post(f'{BACKEND_URL}/recommend', files=files, data=form_data, headers=headers, timeout=30)
                    if r.status_code == 200:
                        data = r.json()
                        recommendations = data.get('recommendations', [])

                        if not recommendations:
                            st.warning("No recommendations found.")
                        else:
                            st.success("Here are your vibe matches 🎵")
                            for rec in recommendations:
                                col1, col2 = st.columns([1, 4])
                                with col1:
                                    if rec['album_art']:
                                        st.image(rec['album_art'])
                                with col2:
                                    st.markdown(f"**{rec['name']}** — {', '.join(rec['artists'])}")
                                    st.caption(f"Album: *{rec['album']}*")
                                    st.markdown(f"[▶️ Listen on Spotify]({rec['spotify_url']})")
                                st.divider()

                    elif r.status_code == 401:
                        st.error("Session expired. Please log in again.")
                        st.session_state.access_token = None
                        st.session_state.user_name = None
                        st.rerun()

                    elif r.status_code == 404:
                        st.warning("No tracks found in the selected source. Try another one.")

                    else:
                        st.error(f"Backend error: {r.status_code}")
                        try:
                            st.json(r.json())
                        except:
                            pass

                except requests.exceptions.ConnectionError:
                    st.error("Could not connect to backend. Is it running?")
                except requests.exceptions.Timeout:
                    st.error("Request timed out. The backend might be processing - try again.")
                except Exception as e:
                    st.error(f"An unknown error occurred: {e}")
    
    # Logout button
    if st.button("🚪 Logout"):
        st.session_state.access_token = None
        st.session_state.refresh_token = None
        st.session_state.user_name = None
        st.session_state.playlists = []
        st.rerun()