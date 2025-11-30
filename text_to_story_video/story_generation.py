# ==========================================================
# story_generation.py
# ==========================================================
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "t5-small"
_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def expand_statements_to_story(statements: list[str], max_len: int = 256) -> str:
    """
    Turns short bullet-like statements into a single story.
    We also make sure punctuation is present so spaCy can split it later.
    """
    # make a simple baseline story from user lines
    base_story = ". ".join(statements) + "."

    prompt = (
        "Write a short, coherent story connecting these events: "
        + " ; ".join(statements)
    )
    inputs = _tokenizer(prompt, return_tensors="pt")
    output_ids = _model.generate(
        **inputs,
        max_length=max_len,
        num_beams=8,
        no_repeat_ngram_size=6,
        early_stopping=True,
    )
    generated = _tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # if model returns something weird / single sentence, fall back
    if len(generated.split(".")) < 2:
        return base_story
    return generated
