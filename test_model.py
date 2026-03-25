from transformers import pipeline
import re



def generate_bio(name, role, skills, hobbies):
    pipe = pipeline("text-generation", model="unsloth/gemma-3-270m")

    prompt = (
        "Write a concise, professional 2-3 sentence biography based on the information below. "
        "Do NOT invent any companies, dates, or personal events.\n\n"
        "Name: {name}\n"
        "Role: {role}\n"
        "Skills: {skills}\n"
        "Hobbies: {hobbies}\n\n"
        "Biography (rewrite concisely and professionally):"
    )


    result = pipe(
        prompt,
        max_new_tokens=80,       
        temperature=0.3,         
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.2,
        do_sample=True
    )

    bio_text = result[0]['generated_text'].replace(prompt, "").strip()
    bio_text = re.sub(r'\s+', ' ', bio_text)  # remove extra spaces
    bio_text = re.sub(r'\.\.+', '.', bio_text)  # remove repeated periods

    print("Generated Biography:\n", bio_text)
    return bio_text