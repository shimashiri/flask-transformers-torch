# flask-transformers-torch
from flask import Flask, render_template_string, request
from transformers import pipeline

app = Flask(__name__)

# بارگذاری مدل خلاصه‌سازی از HuggingFace
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>🧠 AI Text Summarizer</title>
    <style>
        body { font-family: Arial; background: #0f172a; color: #f8fafc; padding: 40px; text-align: center; }
        textarea { width: 80%; height: 200px; border-radius: 10px; padding: 10px; border: none; font-size: 16px; }
        button { padding: 10px 20px; background: #2563eb; border: none; color: white; border-radius: 8px; cursor: pointer; }
        button:hover { background: #1d4ed8; }
        .result { background: #1e293b; padding: 20px; border-radius: 10px; margin-top: 20px; }
    </style>
</head>
<body>
    <h1>🧠 AI Text Summarizer</h1>
    <form method="POST">
        <textarea name="text" placeholder="Paste your text here..." required></textarea><br><br>
        <button type="submit">Summarize</button>
    </form>

    {% if summary %}
        <div class="result">
            <h3>📝 Summary:</h3>
            <p>{{ summary }}</p>
        </div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    summary = None
    if request.method == "POST":
        text = request.form["text"]
        if len(text.strip()) > 0:
            result = summarizer(text, max_length=130, min_length=30, do_sample=False)
            summary = result[0]["summary_text"]
    return render_template_string(HTML, summary=summary)

if __name__ == "__main__":
    app.run(debug=True)
