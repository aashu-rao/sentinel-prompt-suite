import os
import time
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 1. LOAD THE DATA
df = pd.read_csv("optimized_results.csv")

# 2. SELECT A SAMPLE (Let's test 3 prompts to save time)
test_df = df.sample(3).copy()

def get_ai_response(prompt_text):
    """Simple function to get an answer for a specific prompt."""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt_text}]
    )
    time.sleep(2) # Rate limit safety
    return response.choices[0].message.content

def judge_answers(original_ans, optimized_ans):
    """The Judge Agent: Compares two answers and gives a score."""
    judge_system_prompt = (
        "You are an impartial Quality Auditor. Grade two AI responses on a scale of 1-10. "
        "Focus on accuracy, professional tone, and structure. "
        "Output ONLY in this format: Original: [score], Optimized: [score], Winner: [Original/Optimized]"
    )
    
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": judge_system_prompt},
            {"role": "user", "content": f"Answer A (Original): {original_ans}\n\nAnswer B (Optimized): {optimized_ans}"}
        ]
    )
    return response.choices[0].message.content

# 3. RUN THE TOURNAMENT
results = []
print("🏆 Starting the AI Tournament...")

for index, row in test_df.iterrows():
    print(f"Testing Prompt #{index}...")
    
    # Get answers for both versions
    ans_a = get_ai_response(row['Prompts'])
    ans_b = get_ai_response(row['Optimized_Prompt'])
    
    # Let the judge decide
    verdict = judge_answers(ans_a, ans_b)
    
    print(f"Verdict: {verdict}\n")
    results.append(verdict)

print("✨ Evaluation Complete!")