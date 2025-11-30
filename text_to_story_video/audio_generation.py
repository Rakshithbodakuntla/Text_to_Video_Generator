# ==========================================================
# audio_generation.py
# ==========================================================
import os
from gtts import gTTS

ASSETS_DIR = "assets/output"
os.makedirs(ASSETS_DIR, exist_ok=True)


def story_to_audio(story_text: str, out_name="story_audio.mp3", lang="en"):
    path = os.path.join(ASSETS_DIR, out_name)
    tts = gTTS(text=story_text, lang=lang)
    tts.save(path)
    print(f"🔊 Audio narration saved at: {path}")
    return path
