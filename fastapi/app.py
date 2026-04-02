from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
import os
from dotenv import load_dotenv
import spacy
from textblob import TextBlob

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("Please set GROQ_API_KEY in your .env file!")

client = Groq(api_key=api_key)

# -------------------------------
# Load NLP model
# -------------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# FastAPI app
# -------------------------------
app = FastAPI(title="Groq Story Generator with NLP")

# Input schema
class StoryRequest(BaseModel):
    idea: str
    genre: str = ""
    length: int = 500  # default word count

# Response schema
class StoryResponse(BaseModel):
    entities: list
    keywords: list
    sentiment: dict
    story: str
    
@app.get("/")
async def root():
    return {"message": "Welcome to the Groq Story Generator API! Use /docs to explore endpoints."}    

@app.post("/generate-story", response_model=StoryResponse)
async def generate_story(request: StoryRequest):
    idea = request.idea.strip()
    if not idea:
        raise HTTPException(status_code=400, detail="Idea cannot be empty.")

    # --- NLP Analysis ---
    doc = nlp(idea)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    keywords = [token.text for token in doc if token.is_alpha and not token.is_stop]
    sentiment = TextBlob(idea).sentiment
    sentiment_dict = {"polarity": sentiment.polarity, "subjectivity": sentiment.subjectivity}

    # --- Groq Story Generation ---
    prompt = f"""Write a {request.length}-word {request.genre} story based on this idea:
{idea}

Use these entities in the story: {', '.join([ent[0] for ent in entities]) if entities else 'None'}
Include the keywords: {', '.join(keywords) if keywords else 'None'}
Adjust the tone based on sentiment polarity {sentiment.polarity:.2f} (negative = sad, positive = happy)."""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=request.length * 2
        )
        story = response.choices[0].message.content

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating story: {e}")

    return StoryResponse(
        entities=entities,
        keywords=keywords,
        sentiment=sentiment_dict,
        story=story
    )