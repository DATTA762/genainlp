
# import streamlit as st
# from groq import Groq
# import os
# from dotenv import load_dotenv

# # -------------------------------
# # Load .env variables
# # -------------------------------
# load_dotenv()  # loads environment variables from .env

# api_key = os.getenv("GROQ_API_KEY")

# if not api_key:
#     st.error("⚠️ Please set your GROQ_API_KEY environment variable in .env!")
# else:
#     client = Groq(api_key=api_key)

# # -------------------------------
# # Streamlit UI
# # -------------------------------
# st.title("🌟 Groq Story Generator")

# idea = st.text_area("Your Story Idea:", "")
# genre = st.text_input("Genre (optional):", "")
# length = st.slider("Desired Story Length (approx words):", 100, 2000, 500)

# if st.button("Generate Story"):
#     if idea.strip() == "":
#         st.warning("Please enter an idea first!")
#     else:
#         with st.spinner("Generating story using Groq..."):
#             try:
#                 prompt = f"Write a {length}-word {genre} story about:\n{idea}"

#                 response = client.chat.completions.create(
#                     model="llama-3.1-8b-instant",  # fast + cheap
#                     messages=[
#                         {"role": "user", "content": prompt}
#                     ],
#                     temperature=0.7,
#                     max_tokens=length * 2
#                 )

#                 story = response.choices[0].message.content

#                 st.subheader("📖 Your Story")
#                 st.write(story)
#                 st.download_button("📥 Download Story", story, file_name="story.txt")

#             except Exception as e:
#                 st.error(f"⚠️ Error generating story: {e}")
import streamlit as st
from groq import Groq
import os
from dotenv import load_dotenv
import spacy
from textblob import TextBlob

# -------------------------------
# Load .env variables
# -------------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("⚠️ Please set your GROQ_API_KEY environment variable in .env!")
else:
    client = Groq(api_key=api_key)

# -------------------------------
# Load NLP model
# -------------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌟 Smart Groq Story Generator with NLP")

idea = st.text_area("Your Story Idea:", "")
genre = st.text_input("Genre (optional):", "")
length = st.slider("Desired Story Length (approx words):", 100, 2000, 500)

if st.button("Analyze & Generate Story"):
    if idea.strip() == "":
        st.warning("Please enter an idea first!")
    else:
        # --- NLP Analysis ---
        doc = nlp(idea)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        keywords = [token.text for token in doc if token.is_alpha and not token.is_stop]
        sentiment = TextBlob(idea).sentiment

        st.subheader("🧠 NLP Analysis")
        st.write("**Entities:**", entities if entities else "No entities detected")
        st.write("**Keywords:**", keywords if keywords else "No keywords detected")
        st.write(f"**Sentiment:** Polarity={sentiment.polarity}, Subjectivity={sentiment.subjectivity}")

        # --- Story Generation ---
        with st.spinner("Generating story using Groq..."):
            try:
                # Build smarter prompt using NLP data
                prompt = f"""Write a {length}-word {genre} story based on this idea:
{idea}

Use these entities in the story: {', '.join([ent[0] for ent in entities]) if entities else 'None'}
Include the keywords: {', '.join(keywords) if keywords else 'None'}
Adjust the tone based on sentiment polarity {sentiment.polarity:.2f} (negative = sad, positive = happy)."""

                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=length * 2
                )

                story = response.choices[0].message.content

                st.subheader("📖 Your Story")
                st.write(story)
                st.download_button("📥 Download Story", story, file_name="story.txt")

            except Exception as e:
                st.error(f"⚠️ Error generating story: {e}")