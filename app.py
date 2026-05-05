"""
app.py
Employee Self-Service Search Portal — runs 100% locally.
No Azure, no API keys, no internet needed.

Usage:
    pip install -r requirements.txt
    python app.py
    Open http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
from search_engine import engine

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/search")
def search():
    query    = request.args.get("q", "").strip()
    category = request.args.get("category", "").strip()

    if not query:
        return jsonify({"results": [], "count": 0, "query": ""})

    results = engine.search(
        query,
        category_filter=category if category else None
    )

    return jsonify({
        "results": results,
        "count": len(results),
        "query": query
    })


if __name__ == "__main__":
    print("\n🚀 Employee Search Portal is running!")
    print("   Open your browser → http://localhost:5000\n")
    app.run(debug=True)
