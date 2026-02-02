import streamlit as st
from google import genai
from google.genai import types
from google.api_core import exceptions
from tavily import TavilyClient
import time
import os
from dotenv import load_dotenv
import yt_dlp

# --- CONFIGURATION ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GEMINI_API_KEY or not TAVILY_API_KEY:
    st.error("API Keys missing.")
    st.stop()

# Initialize client
client = genai.Client(api_key=GEMINI_API_KEY)
tavily = TavilyClient(api_key=TAVILY_API_KEY)

st.set_page_config(page_title="Video Analyst Agent", layout="wide")
st.title("Video Fact-Checker Agent")

model_name = "Gemini 3 Flash"
st.markdown(f"> **{model_name} + Tavily Search**")


# --- TOOLS ---
def search_web(query: str):
    """
    Deep search to verify claims using Tavily.
    """
    print(f"Searching: {query}")
    st.write(f"**Searching**: {query}")
    try:
        response = tavily.search(query=query, search_depth="advanced", max_results=3)
        context = [f"SOURCE: {r['url']}\nCONTENT: {r['content'][:800]}..." for r in response.get('results', [])]
        return "\n\n".join(context)
    except Exception as e:
        return f"Search Error: {e}"


def download_video_from_url(url):
    """
    Downloads a YouTube video to a temp file using yt-dlp.
    """
    output_filename = "downloaded_video.mp4"

    if os.path.exists(output_filename):
        os.remove(output_filename)

    ydl_opts = {
        'format': 'worst[ext=mp4]',
        'outtmpl': output_filename,
        'quiet': True,
        'no_warnings': True,
    }

    with st.spinner("Downloading video from YouTube..."):
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

    return output_filename


def upload_to_gemini(video_path):
    """
    Uploads local video path to Gemini and polls for readiness.
    """
    # Wrap the entire process in a spinner
    with st.spinner("Uploading and processing video with Gemini..."):
        try:
            video_file = client.files.upload(file=video_path)

            while video_file.state.name == "PROCESSING":
                time.sleep(2)
                video_file = client.files.get(name=video_file.name)

            if video_file.state.name == "FAILED":
                raise ValueError(f"Video processing failed: {video_file.error.message}")

            # Spinner automatically closes when this block finishes
            return video_file

        except Exception as e:
            st.error(f"Upload failed: {e}")
            st.stop()

# --- UI ---
st.sidebar.header("Input Source")
source_type = st.sidebar.radio("Select Video Source", ["YouTube URL", "Upload File"])

youtube_url = None
uploaded_file = None

# Input Selection
if source_type == "YouTube URL":
    youtube_url = st.text_input("Paste YouTube Link here")
elif source_type == "Upload File":
    uploaded_file = st.file_uploader("Upload a video", type=['mp4', 'mov', 'avi'])

# --- AGENT ---
if st.button("Run Fact-Check Agent"):

    video_path = None

    # PREPARE VIDEO
    try:
        if source_type == "YouTube URL":
            if not youtube_url:
                st.warning("Please enter a YouTube URL.")
                st.stop()
            video_path = download_video_from_url(youtube_url)

        elif source_type == "Upload File":
            if not uploaded_file:
                st.warning("Please upload a file.")
                st.stop()
            # Save uploaded file to temp path
            video_path = "temp_upload.mp4"
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

    except Exception as e:
        st.error(f"Error preparing video: {e}")
        st.stop()

    # RUN AGENT
    if video_path:
        try:
            video_ref = upload_to_gemini(video_path)

            # Use st.status to show the agent's thought process
            with st.status("Agent is analyzing video...", expanded=True) as status:
                st.write(f"Video uploaded. Initializing {model_name}...")

                retry_count = 0
                max_retries = 5
                response = None

                while retry_count < max_retries:
                    try:
                        response = client.models.generate_content(
                            model="gemini-3-flash-preview", # gemini-2.5-flash
                            contents=[
                                video_ref,
                                "Fact-check this video. Identify principal assertions and verify them with search_web."
                            ],
                            config=types.GenerateContentConfig(
                                tools=[search_web],
                                system_instruction="""
                                You are a Fact-Checking Agent.
                                1. Identify principal assertions in the video.
                                2. Use `search_web` to verify them.
                                3. Provide a 'Verdict' (True/False) and Evidence for each.
                                """
                            )
                        )
                        break  # Success, exit loop

                    except exceptions.ResourceExhausted:
                        retry_count += 1
                        wait_time = 30 * retry_count
                        st.warning(f"Quota hit. Retrying in {wait_time}s...")
                        time.sleep(wait_time)

                    except Exception as e:
                        st.error(f"Unexpected error: {e}")
                        break

                status.update(label="Fact-Check Complete", state="complete", expanded=False)

            if response:
                st.divider()
                st.markdown("### Fact-Check Report")
                st.markdown(response.text)
            else:
                st.error("Failed to generate report. Please try again later.")

            # Cleanup temp file
            if os.path.exists(video_path):
                os.remove(video_path)

        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")