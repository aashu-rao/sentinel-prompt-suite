import os
import time
import re
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def clean_text(text):
    """Removes messy encoding symbols from Excel/CSV exports."""
    if not isinstance(text, str): return text
    replacements = {
        'â€œ': '"', 'â€': '"', 'â€™': "'", 'â€“': "-", 
        'â‚¹': 'Rs.', 'â€¢': '*', 'Â': ''
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.strip()

# 1. Load the 'messy' file
df = pd.read_csv("optimized_results.csv", encoding='latin1')

# 2. Clean the existing text
df['Prompts'] = df['Prompts'].apply(clean_text)
if 'Optimized_Prompt' in df.columns:
    df['Optimized_Prompt'] = df['Optimized_Prompt'].apply(clean_text)

# 3. Find missing optimizations
# We define 'missing' as empty, NaN, or shorter than 20 characters
missing_mask = (df['Optimized_Prompt'].isna()) | (df['Optimized_Prompt'].str.len() < 20)
rows_to_fix = df[missing_mask]

print(f"Found {len(rows_to_fix)} prompts that need repair...")

def fix_prompt(raw_text):
    """Re-attempts optimization with a safer delay."""
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a Senior Prompt Engineer. Rewrite the prompt to be professional and add 'Think step-by-step'."},
                {"role": "user", "content": raw_text}
            ]
        )
        time.sleep(3) # Increased delay to prevent skipping
        return response.choices[0].message.content
    except:
        return None

# 4. Run the repair loop
for index in rows_to_fix.index:
    print(f"Repairing Row {index}...")
    new_val = fix_prompt(df.at[index, 'Prompts'])
    if new_val:
        df.at[index, 'Optimized_Prompt'] = clean_text(new_val)

# 5. Save with 'utf-8-sig' (This makes it look perfect in Excel)
df.to_csv("final_clean_results.csv", index=False, encoding='utf-8-sig')

print("\n" + "="*30)
print("✨ CLEANUP COMPLETE!")
print("File Saved: final_clean_results.csv")
print("="*30)