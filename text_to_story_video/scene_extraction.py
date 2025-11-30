# ==========================================================
# scene_extraction.py
# ==========================================================
import spacy
nlp = spacy.load("en_core_web_sm")


def split_story_into_scenes(story: str, max_sent_per_scene=2):
    """
    Splits a story into scenes (grouped sentences).
    Uses spaCy sentence segmentation. If the story is one long sentence,
    we also try splitting by semicolons.
    """
    doc = nlp(story)
    sentences = [sent.text.strip() for sent in doc.sents]

    # fallback: some stories have no proper sentence boundaries
    if len(sentences) <= 1 and ";" in story:
        sentences = [s.strip() for s in story.split(";") if s.strip()]

    scenes = []
    for i in range(0, len(sentences), max_sent_per_scene):
        scenes.append(" ".join(sentences[i:i + max_sent_per_scene]))
    return scenes


def extract_scene_entities(scene_text: str):
    """
    Extracts main characters and places using Named Entity Recognition (NER).
    """
    doc = nlp(scene_text)
    characters = [ent.text for ent in doc.ents if ent.label_ in ["PERSON", "ORG"]]
    places = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC", "FAC"]]
    return {
        "text": scene_text,
        "characters": list(set(characters)),
        "places": list(set(places)),
    }


def build_image_prompt(scene_info: dict):
    """
    Builds an image prompt based on the scene text and extracted entities.
    """
    base = f"cinematic illustration, {scene_info['text']}"
    if scene_info["places"]:
        base += f", background: {scene_info['places'][0]}"
    if scene_info["characters"]:
        base += f", characters: {', '.join(scene_info['characters'])}"
    return base
