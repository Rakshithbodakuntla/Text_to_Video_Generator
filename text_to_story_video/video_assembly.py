from moviepy.editor import ImageClip, TextClip, CompositeVideoClip, concatenate_videoclips, AudioFileClip
import random

def make_video_from_images(image_paths, audio_path, scene_texts=None, out_name="final_story_video.mp4"):
    print("🎞️ Creating animated story video with motion...")

    clips = []
    for idx, img_path in enumerate(image_paths):
        # Random pan & zoom for a dynamic look
        zoom = random.uniform(1.05, 1.15)
        start_x = random.uniform(-50, 50)
        start_y = random.uniform(-30, 30)

        clip = (
            ImageClip(img_path)
            .resize(width=1280)
            .set_duration(5)
            .fx(lambda c: c.resize(lambda t: 1 + 0.02 * t))  # slow zoom
            .set_position(("center", "center"))
            .set_start(0)
        )

        # Add caption
        caption = scene_texts[idx] if scene_texts else ""
        if caption:
            txt = (
                TextClip(caption, fontsize=40, color="white", font="Arial-Bold", size=(1200, None))
                .set_position(("center", "bottom"))
                .set_duration(5)
            )
            clip = CompositeVideoClip([clip, txt])

        clips.append(clip)

    final = concatenate_videoclips(clips, method="compose")

    if audio_path:
        audio = AudioFileClip(audio_path)
        final = final.set_audio(audio)

    final.write_videofile(f"assets/output/{out_name}", fps=18, codec="libx264", audio_codec="aac")
