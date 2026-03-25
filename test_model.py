# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("text-generation", model="gpt2") 

prompt =  "make tuna sandwich."
result = pipe(prompt, max_length=200)

print(result)



# post processing 
# prompt : few shot example 