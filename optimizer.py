import os
import time
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# 1. LOAD THE KEY FIRST
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# 2. CHECK THE KEY BEFORE PROCEEDING
if not api_key:
    print("❌ ERROR: Key still not found by optimizer.py.")
    print("Trying manual path check...")
    load_dotenv(dotenv_path='.env')
    api_key = os.getenv("GROQ_API_KEY")

if api_key:
    print(f"✅ Key Found! Processing using: {api_key[:7]}...")
else:
    print("❌ Critical Failure: Please re-save your .env file and try again.")
    exit()

# 3. SETUP CLIENT
client = Groq(api_key=api_key)

# 4. LOAD AND CLEAN DATA
try:
    df = pd.read_csv("prompts.csv", encoding='latin1')
    df = df.dropna(subset=['Prompts'])
except Exception as e:
    print(f"❌ Error loading CSV: {e}")
    exit()

# 5. DEFINE LOGIC
optimizer_system_role = (
    "You are a Senior Prompt Engineer. Your task is to rewrite the user's prompt "
    "to be more professional, include clear constraints, and add 'Think step-by-step'. "
    "Return ONLY the rewritten expert prompt."
)

def get_better_prompt(raw_text):
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": optimizer_system_role},
                {"role": "user", "content": f"Optimize this prompt: {raw_text}"}
            ]
        )
        time.sleep(2) # Stay under the 30 RPM limit
        return response.choices[0].message.content
    except Exception as e:
        return f"ERROR: {e}"

# 6. RUN
print(f"🚀 Starting optimization for {len(df)} prompts...")
df['Optimized_Prompt'] = df['Prompts'].apply(get_better_prompt)
df.to_csv("optimized_results.csv", index=False)
print("✨ Success! Check 'optimized_results.csv'")