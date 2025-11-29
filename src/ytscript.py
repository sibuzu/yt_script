import argparse
import os
import sys
import glob
from pathlib import Path
import yt_dlp
from faster_whisper import WhisperModel
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
GEMINI_MODEL_NAME = "gemini-2.5-flash"  # As requested by user
OUTPUT_DIR_CC = "cc"
OUTPUT_DIR_SUMMARY = "summary"

def setup_directories():
    os.makedirs(OUTPUT_DIR_CC, exist_ok=True)
    os.makedirs(OUTPUT_DIR_SUMMARY, exist_ok=True)

def get_video_info(url):
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
            return info
        except Exception as e:
            print(f"Error extracting video info: {e}")
            sys.exit(1)

def download_subtitles(url, title):
    print(f"Attempting to download subtitles for: {title}")
    output_template = os.path.join(OUTPUT_DIR_CC, f"{title}.%(ext)s")
    
    ydl_opts = {
        'skip_download': True,
        'writesubtitles': True,
        'writeautomaticsub': False, # Only manual subs first? User said "original language subtitles". 
                                    # Usually 'writesubtitles' gets manual, 'writeautomaticsub' gets auto.
                                    # User said "check if there are subtitles", implying manual ones preferred.
        'subtitleslangs': ['en', 'zh-Hant', 'zh-Hans', 'all'], # Try to get common ones or all? 
                                                               # "download its original language subtitles"
                                                               # yt-dlp tries to download all available if not specified or 'all'.
                                                               # Let's try to grab the first available one or 'all'.
        'outtmpl': output_template,
        'quiet': True,
    }
    
    # First check if we can get manual subs
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
            if 'subtitles' in info and info['subtitles']:
                print("Manual subtitles found. Downloading...")
                ydl.download([url])
                return True
        except yt_dlp.utils.DownloadError as e:
            print(f"Warning: Failed to download subtitles: {e}")
            return False
        except Exception as e:
            print(f"Warning: Unexpected error checking/downloading subtitles: {e}")
            return False
    
    print("No manual subtitles found.")
    return False

def download_audio_and_transcribe(url, title):
    print(f"Downloading audio for transcription: {title}")
    audio_path = os.path.join(OUTPUT_DIR_CC, f"{title}") # yt-dlp adds extension
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': audio_path + ".%(ext)s",
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'quiet': True,
    }
    
    # Find the downloaded file (it should be .mp3)
    mp3_file = f"{audio_path}.mp3"
    
    # Check if audio already exists
    if os.path.exists(mp3_file):
        print(f"Audio file already exists: {mp3_file}. Skipping download.")
    else:
        # Fallback check for other extensions or if not found
        # If we didn't check specifically for mp3 before, we might want to rely on glob after download attempt
        # But here we want to skip download.
        # Let's try to download only if file doesn't exist.
        
        # Actually, yt-dlp is smart enough to skip if file exists, but we forced overwrite? 
        # No, default is to skip. But we want to be explicit and maybe skip the overhead of launching yt-dlp if possible.
        # However, yt-dlp handles "continue" well. 
        # Let's just rely on yt-dlp's skip or check file existence.
        
        # The user explicitly asked to check.
        files = glob.glob(f"{audio_path}.*")
        if files:
             print(f"Audio file already exists: {files[0]}. Skipping download.")
             mp3_file = files[0]
        else:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            
            if not os.path.exists(mp3_file):
                files = glob.glob(f"{audio_path}*")
                if files:
                    mp3_file = files[0]
                else:
                    print("Error: Audio file not found after download.")
                    sys.exit(1)
            
    print("Transcribing audio with fast-whisper...")
    model_size = "small" # Using small for speed as requested "fast-whisper"
    model = WhisperModel(model_size, device="cpu", compute_type="int8") # explicit cpu/int8 for compatibility
    
    segments, info = model.transcribe(mp3_file, beam_size=5)
    
    srt_path = os.path.join(OUTPUT_DIR_CC, f"{title}.srt")
    
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments, start=1):
            # Format timestamp: HH:MM:SS,mmm
            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)
            text = segment.text.strip()
            
            # Real-time output
            print(f"[{start} --> {end}] {text}")
            
            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")
            
    print(f"Transcription saved to {srt_path}")
    
    # Clean up audio file
    try:
        os.remove(mp3_file)
    except OSError:
        pass
        
    return srt_path

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def generate_summary(srt_path, title):
    print(f"Generating summary for: {title}")
    
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY or GOOGLE_API_KEY not found in environment variables.")
        sys.exit(1)
        
    genai.configure(api_key=api_key)
    
    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            srt_content = f.read()
    except FileNotFoundError:
        print(f"Error: Subtitle file not found: {srt_path}")
        sys.exit(1)
        
    prompt = f"請整理 '{title}' 的字幕。提供一個簡潔且有信息的中文摘要。\n\n{srt_content}"
    
    try:
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        response = model.generate_content(prompt)
        summary_text = response.text
        
        summary_path = os.path.join(OUTPUT_DIR_SUMMARY, f"{title}.srt") # User requested .srt for summary
        
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(summary_text)
            
        print(f"Summary saved to {summary_path}")
        
    except Exception as e:
        print(f"Error generating summary with Gemini: {e}")
        # Fallback to 1.5 flash if 2.5 fails?
        if "404" in str(e) or "not found" in str(e).lower():
             print("Retrying with gemini-1.5-flash...")
             try:
                model = genai.GenerativeModel("gemini-1.5-flash")
                response = model.generate_content(prompt)
                summary_text = response.text
                summary_path = os.path.join(OUTPUT_DIR_SUMMARY, f"{title}.srt")
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write(summary_text)
                print(f"Summary saved to {summary_path}")
             except Exception as e2:
                 print(f"Retry failed: {e2}")

def main():
    parser = argparse.ArgumentParser(description="Download YouTube subtitles/audio and summarize with Gemini.")
    parser.add_argument("url", help="YouTube Video URL")
    args = parser.parse_args()
    
    setup_directories()
    
    info = get_video_info(args.url)
    title = info.get('title', 'video')
    # Sanitize title for filename
    safe_title = "".join([c for c in title if c.isalpha() or c.isdigit() or c in (' ', '-', '_')]).strip()
    safe_title = safe_title.replace(" ", "_")
    
    target_srt = os.path.join(OUTPUT_DIR_CC, f"{safe_title}.srt")
    
    # Check if SRT already exists
    if os.path.exists(target_srt):
        print(f"Subtitle file already exists: {target_srt}. Skipping download/transcription.")
        srt_file = target_srt
        has_subs = True # Effectively treated as having subs
    else:
        # 1 & 2. Check and download subtitles
        # We need to check if we successfully downloaded a subtitle file.
        # yt-dlp download might produce a file like "title.en.srt".
        # We need to find it.
        
        has_subs = download_subtitles(args.url, safe_title)
        
        srt_file = None
        if has_subs:
            # Find the downloaded srt file
            # It might be safe_title.en.srt or similar
            potential_files = glob.glob(os.path.join(OUTPUT_DIR_CC, f"{safe_title}*.srt"))
            if potential_files:
                srt_file = potential_files[0]
                # Rename to strictly safe_title.srt if needed or just use it?
                # User asked for "cc/<title>.srt".
                # If yt-dlp gives "cc/Title.en.srt", we should probably rename it to "cc/Title.srt" to match spec exactly.
                if srt_file != target_srt:
                    os.rename(srt_file, target_srt)
                    srt_file = target_srt
            else:
                print("Warning: Subtitle download reported success but file not found. Falling back to transcription.")
                has_subs = False
                
        if not has_subs:
            # 3. Transcribe
            srt_file = download_audio_and_transcribe(args.url, safe_title)
        
    # 4. Summarize
    if srt_file:
        # Check if summary already exists? User didn't explicitly ask, but it's good practice.
        # "check srt or video ... can skip this step" -> usually refers to the download/transcribe part.
        # But let's check summary too to be safe? 
        # "check srt or video whether already downloaded" -> implies input files.
        # I will stick to just checking input files for now as requested.
        generate_summary(srt_file, safe_title)
    else:
        print("Error: No subtitle file available for summarization.")

if __name__ == "__main__":
    main()
