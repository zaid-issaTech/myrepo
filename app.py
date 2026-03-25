from flask import Flask, render_template, request
from transformers import pipeline
import re
from test_model import generate_bio

app = Flask(__name__)

# Load your Gemma model
pipe = pipeline("text-generation", model="unsloth/gemma-3-270m")


@app.route("/", methods=["GET", "POST"])
def index():
    bio = ""
    if request.method == "POST":
        name = request.form.get("name")
        role = request.form.get("role")
        skills = request.form.get("skills")
        hobbies = request.form.get("hobbies")
        bio = generate_bio(name, role, skills, hobbies)
    return render_template("index.html", bio=bio)

if __name__ == "__main__":
    app.run(debug=True)