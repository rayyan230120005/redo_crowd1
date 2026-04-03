# sources/youtube_source.py
# Extracts a streamable URL from a YouTube link using yt-dlp
# OpenCV then treats it like any other video stream

import yt_dlp
import cv2

def get_youtube_stream_url(youtube_url: str) -> str:
    """
    Uses yt-dlp to extract the best available direct video stream URL.
    This URL can be passed directly to cv2.VideoCapture().
    
    We specifically request a format that has both video AND audio in a 
    single stream, since some YouTube formats separate them. We also prefer
    mp4 for maximum OpenCV compatibility.
    """
    ydl_opts = {
        # 'best[ext=mp4]' means: best quality single-file mp4 stream
        # Fallback to 'best' if no mp4 available
        'format': 'best[ext=mp4]/best',
        
        # Don't actually download — we just want the URL
        'quiet': True,
        'no_warnings': True,
    }

    print(f"[YouTube] Extracting stream URL from: {youtube_url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        stream_url = info['url']
        print(f"[YouTube] Stream title: {info.get('title', 'Unknown')}")
        print(f"[YouTube] Duration: {info.get('duration', 'Live')} seconds")
    
    return stream_url


def open_youtube_capture(youtube_url: str) -> cv2.VideoCapture:
    """
    Returns a cv2.VideoCapture object pointed at the YouTube stream.
    After this, it behaves identically to a webcam capture — you just call
    cap.read() in a loop to get frames.
    """
    stream_url = get_youtube_stream_url(youtube_url)
    cap = cv2.VideoCapture(stream_url)

    if not cap.isOpened():
        raise RuntimeError(
            f"Failed to open YouTube stream. "
            f"The extracted URL may have expired or the video is unavailable."
        )
    
    return cap