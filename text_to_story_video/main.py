# ==========================================================
# main.py
# Text-to-Story Video Generator (Local SD Turbo + spaCy)
# ==========================================================

from story_generation import expand_statements_to_story
from scene_extraction import (
    split_story_into_scenes,
    extract_scene_entities,
    build_image_prompt,
)
from audio_generation import story_to_audio
from video_assembly import make_video_from_images
from image_generation_ai import load_pipeline, generate_cartoon_scene


def main():
    print("\n🎬 TEXT-TO-STORY VIDEO GENERATOR (Local SD Turbo Version)\n")

    # 1) User input (you can make this dynamic / from UI / from file)
    user_statements = [
        "A lonely boy walks in the park",
        "suddenly sees a puppy",
        "he took it home",
        "they become best friends",
    ]

    # 2) Expand to story (make sure it has punctuation)
    story = expand_statements_to_story(user_statements)
    print("\n=== Generated Story ===\n", story)

    # 3) Split into scenes (spaCy-based)
    # set max_sent_per_scene=1 to force 1 image per sentence
    scenes = split_story_into_scenes(story, max_sent_per_scene=1)
    print(f"\n📜 Total Scenes Detected: {len(scenes)}\n")

    # 4) Generate images per scene using local SD Turbo
    pipe = load_pipeline()
    image_paths = []

    for idx, scene in enumerate(scenes):
        info = extract_scene_entities(scene)
        prompt = build_image_prompt(info)
        print(f"🖋️ Scene {idx+1} prompt: {prompt}")

        img_path = generate_cartoon_scene(
            prompt=prompt,
            idx=idx,
            pipe=pipe,
            style="cartoon",   # or "anime" / "cinematic"
            size=1032           # smaller = faster on CPU
        )
        image_paths.append(img_path)

    # 5) Audio narration
    audio_path = story_to_audio(story)

    # 6) Video assembly
    if not image_paths:
        print("⚠️ No images generated. Skipping video.")
        return

    video_path = make_video_from_images(image_paths, audio_path)
    print("\n✅ Final video created at:", video_path)


if __name__ == "__main__":
    main()
