import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

try:
    # Configure the client with your API key
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not found in .env file.")
        exit()
        
    genai.configure(api_key=api_key)

    print("--- Available Models for your API Key ---")

    # List all models
    for model in genai.list_models():
        # Check if the model supports the 'generateContent' method
        if 'generateContent' in model.supported_generation_methods:
            print(f"\nModel name: {model.name}")
            print(f"  Supported methods: {model.supported_generation_methods}")
            
    print("\n-------------------------------------------")
    print("Find a model above and copy its name into your .env file for MODELS__GEMINI_MODEL")

except Exception as e:
    print(f"An error occurred: {e}")
    print("Please ensure your GOOGLE_API_KEY is correct and you have enabled the 'Generative Language API'.")