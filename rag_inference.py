import joblib
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
import requests

# ⭐ INITIALIZE GEMINI CLIENT
# It automatically looks for the GEMINI_API_KEY environment variable!
try:
    client = genai.Client()
except Exception as e:
    print("FATAL ERROR: Could not initialize Gemini Client.")
    print("Ensure you have set the GEMINI_API_KEY environment variable.")
    # Exit or handle the error gracefully in a real application
    # For now, we'll just continue to the embedding part
    pass 


# --- EMBEDDING FUNCTION (STILL USING LOCAL OLLAMA) ---
# We keep this part as you are still using bge-m3 via Ollama for embeddings.
def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed",json={"model":"bge-m3"
    ,"input":text_list})
    r.raise_for_status() # Always good to check the status!
    embedding = r.json()["embeddings"]
    return embedding


# --- INFERENCE FUNCTION (NOW USING GEMINI 2.5 FLASH) ---
def inference(prompt):
    # ⭐ FIX: Call the Gemini model using the client object
    if 'client' not in globals():
        raise Exception("Gemini client is not initialized. Check your API key setup!")
        
    print("--- Calling Gemini 2.5 Flash API for response ---")
    
    # Use gemini-2.5-flash for fast and capable text generation
    response = client.models.generate_content(
        model='gemini-2.5-flash', 
        contents=prompt
    )
    
    # ⭐ The actual text is retrieved using the .text property of the response object
    return response.text 


# --- RAG EXECUTION LOGIC ---

df = joblib.load("chunks.joblib")
incoming_query = input("Enter your query: ")
query_embedding = create_embedding([incoming_query])[0]

# find the similarity between the query embedding and each chunk embedding
similarities = cosine_similarity(np.vstack(df['embedding']),[query_embedding])

for i in similarities: print(f"Similarity: {i}")
similarities = similarities.flatten()

df['similarity'] = similarities
df = df.sort_values(by='similarity', ascending=False)
print(df[['id','similarity','text']].head(5))

# making a prompt for the llm
prompt = f'''  I am Teaching physics in my class. Here are some chunks of text from the videos I have taught: {df[['id','similarity','start','end','text']].head(5).to_json(orient='records')} \n\n User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video with timestamps and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course. \n\n
----------------------
{incoming_query} ''' 

response = inference(prompt)

print("Response from LLM:")
print(response)