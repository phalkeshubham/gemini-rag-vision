from flask import Flask, render_template, request, jsonify
import os
import google.generativeai as genai
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import numpy as np
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pickle
import PyPDF2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")

# Global storage
docs = []
index = None
image_text = ""


# ✅ Load Saved Vectors If Exist
def load_vector_db():
    global index, docs
    if os.path.exists("vector_index.faiss") and os.path.exists("docs.pkl"):
        index = faiss.read_index("vector_index.faiss")
        with open("docs.pkl", "rb") as f:
            docs = pickle.load(f)
        print("✅ Loaded saved Vector DB")
    else:
        print("⚠️ No existing Vector DB found")


load_vector_db()


@app.route("/")
def home():
    return render_template("index.html")


# ✅ Upload Document for RAG
@app.route("/upload_doc", methods=["POST"])
def upload_doc():
    global docs, index

    file = request.files['document']
    ext = file.filename.split(".")[-1].lower()
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(save_path)

    text = ""
    if ext == "pdf":
        pdf_reader = PyPDF2.PdfReader(save_path)
        for page in pdf_reader.pages:
            text += page.extract_text()
    else:
        text = file.read().decode("utf-8")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
    docs = text_splitter.split_text(text)

    vectors = []
    for chunk in docs:
        response = genai.embed_content(
            model="models/text-embedding-004",
            content=chunk
        )
        vectors.append(response["embedding"])

    dimension = len(vectors[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(vectors).astype("float32"))

    # ✅ Save FAISS index + docs
    faiss.write_index(index, "vector_index.faiss")
    with open("docs.pkl", "wb") as f:
        pickle.dump(docs, f)

    return "✅ Document embedded & saved! Ask questions anytime."


# ✅ Upload Image & Extract Text
@app.route("/analyze", methods=["POST"])
def analyze():
    global image_text

    image = request.files["image"]
    filename = secure_filename(image.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    image.save(path)

    with open(path, "rb") as img:
        img_bytes = img.read()

    mime = get_mime_type(filename)

    response = model.generate_content([
        {"mime_type": mime, "data": img_bytes},
        "Extract all readable text from this image clearly."
    ])

    image_text = response.text
    return jsonify({"text": image_text})


# ✅ Ask a Question using Image + RAG (User selects source)
@app.route("/ask", methods=["POST"])
def ask():
    global index, docs, image_text

    question = request.form["question"]
    source = request.form.get("source", "both")

    retrieved_context = ""
    image_data = ""

    # ✅ Include RAG only if selected
    if source in ["doc", "both"] and index is not None:
        embed_query = genai.embed_content(
            model="models/text-embedding-004",
            content=question
        )
        q_vec = np.array(embed_query["embedding"]).astype("float32")[None, :]
        _, sim_indices = index.search(q_vec, 3)
        relevant_docs = [docs[i] for i in sim_indices[0]]
        retrieved_context = "\n\n".join(relevant_docs)

    # ✅ Include OCR only if selected
    if source in ["image", "both"]:
        image_data = image_text

    prompt = f"""
You are a precise assistant. Answer ONLY using the selected context.
If answer cannot be found, reply: "Not found in selected source."

Selected Source: {source}

📄 Document Knowledge:
{retrieved_context}

🖼️ Image Extracted Text:
{image_data}

❓ Question:
{question}
"""

    response = model.generate_content(prompt)
    return jsonify({"answer": response.text})


def get_mime_type(filename):
    ext = filename.lower().split('.')[-1]
    if ext in ["jpg", "jpeg"]:
        return "image/jpeg"
    elif ext == "png":
        return "image/png"
    elif ext == "webp":
        return "image/webp"
    return "application/octet-stream"


if __name__ == "__main__":
    if not os.path.exists("uploads"):
        os.makedirs("uploads")
    app.run(host="0.0.0.0", port=5000, debug=True)
