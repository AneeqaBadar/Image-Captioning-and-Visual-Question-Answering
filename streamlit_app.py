import re

import streamlit as st
from PIL import Image
from transformers import pipeline

# Set these to the best models from your notebook.
# If the app runs out of memory on the free host, use a lighter captioner,
# e.g. "microsoft/git-base-coco".
CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
VQA_MODEL = "dandelin/vilt-b32-finetuned-vqa"

st.set_page_config(page_title="Image Captioning + VQA", page_icon="🖼️")


@st.cache_resource(show_spinner="Loading caption model (first run only)...")
def load_captioner():
    return pipeline("image-to-text", model=CAPTION_MODEL)


@st.cache_resource(show_spinner="Loading question-answering model (first run only)...")
def load_vqa():
    return pipeline("visual-question-answering", model=VQA_MODEL)


def missing_object(image, question):
    """For questions like 'what colour are her shoes?', first check the object is visible.
    Returns the object name if the model says it is NOT in the image, otherwise None."""
    m = re.search(r"colou?r\s+(?:is|are|of)\s+(?:her|his|their|the|its|a|an)?\s*([a-z ]+)",
                  question.lower())
    if not m:
        return None
    noun = m.group(1).strip().split()[-1]
    probe = f"Are there any {noun} visible?" if noun.endswith("s") else f"Is there a {noun} visible?"
    reply = load_vqa()(image=image, question=probe)[0]["answer"].lower().strip()
    return noun if reply == "no" else None


st.title("Image Captioning and Visual Question Answering")
st.write("Upload an image to get a caption, then ask questions about it.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
if file is None:
    st.info("Waiting for an image...")
    st.stop()

image = Image.open(file).convert("RGB")
file_key = f"{file.name}-{file.size}"

# New image: reset caption and question history
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.caption = None
    st.session_state.history = []

st.image(image)

if st.session_state.caption is None:
    with st.spinner("Generating caption..."):
        out = load_captioner()(image, max_new_tokens=40)
        st.session_state.caption = out[0]["generated_text"].strip()

st.subheader("Caption")
st.write(st.session_state.caption)

st.subheader("Ask a question about the image")
with st.form("qa_form", clear_on_submit=True):
    question = st.text_input("Your question", placeholder="e.g. What color is the shirt?")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Thinking..."):
        q = question.strip()
        absent = missing_object(image, q)
        if absent:
            answer = f"I can't see any {absent} in this image."
        else:
            answer = load_vqa()(image=image, question=q)[0]["answer"]
        st.session_state.history.append((q, answer))

for q, a in reversed(st.session_state.history):
    st.markdown(f"**Q:** {q}  \n**A:** {a}")
