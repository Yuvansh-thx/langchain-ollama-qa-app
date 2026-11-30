# Simple Question & Answer App (LangChain + Streamlit)

A clean, modern question-answering web app built with **Python**, **LangChain**, and **Streamlit**.  
It runs **100% locally and free with Ollama** on your machine, and also supports **OpenAI-compatible Cloud APIs** (Groq, OpenAI, OpenRouter, Google Gemini) so you can deploy it directly to **Streamlit Community Cloud**.

---

## Table of Contents

1. [How to Use the App](#how-to-use-the-app)
2. [Core Concepts Explained Simply](#core-concepts-explained-simply)
3. [Run Locally with Ollama](#run-locally-with-ollama)
4. [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
5. [Project Structure](#project-structure)

---

## How to Use the App

Once the app opens in your browser:

1. **Choose a Provider (left sidebar):**
   - **Ollama (Local / Remote):** Default for running privately on your own computer with zero API keys.
   - **Cloud API (OpenAI-Compatible):** Best when deployed on Streamlit Community Cloud, or when you want to use fast cloud models like Groq, OpenAI, OpenRouter, or Gemini.
2. **Pick a Model:**
   - For local Ollama, pick a pulled model such as `llama3.2:1b` or `qwen2.5:1.5b` (or type any model you pulled with `ollama pull <model>`).
   - For Cloud API, pick a preset provider, verify the model name, and enter your API key (unless already stored in `.env` or Streamlit Secrets).
3. **Adjust Temperature (`0.0` – `1.0`):**
   - Keep it at `0.0` for factual, repeatable answers. Raise it toward `0.7–1.0` for brainstorming or creative writing.
4. **Ask a Question & Click `Generate`:**
   - Type your question in the **You:** input box and press **Generate**. The model processes your prompt and displays the answer below.

---

## Core Concepts Explained Simply

If you are learning how LLM apps work under the hood, here is what each piece of this project actually does in everyday terms:

### 1. Large Language Model (LLM)
Think of an LLM as a highly read assistant that predicts the most helpful next words based on patterns learned from huge amounts of text. You send it a **prompt** (your question), and it generates a **completion** (the answer).

### 2. LangChain (`ChatOllama`, `ChatOpenAI`, and `.invoke()`)
Different AI providers (Ollama, OpenAI, Groq, Gemini) each have slightly different API formats. **LangChain** acts like a universal power adapter:
- `ChatOllama(...)` talks to a local Ollama server.
- `ChatOpenAI(...)` talks to OpenAI or any OpenAI-compatible cloud endpoint.
- Both expose the exact same `.invoke(question)` method, so the rest of the app doesn't have to care which AI engine is plugged in behind the scenes.

### 3. Ollama (Local AI) vs. Cloud APIs
- **Ollama** runs open-weight models (`llama3.2`, `qwen2.5`, etc.) directly on your laptop's CPU/GPU at `http://localhost:11434`. Nothing leaves your computer, and there are no API bills.
- **Cloud APIs** run larger models on remote servers. You send your question over HTTPS with an **API key**, and the server returns the response. This is what you need if you host the web app on Streamlit Cloud (since Streamlit's servers don't have your local Ollama installed).

### 4. Temperature (`0.0` to `1.0`)
When generating each word, an LLM scores thousands of candidate words by probability. **Temperature** controls how adventurous it is when picking from those candidates:
- **`0.0` (Strict / Deterministic):** Always picks the single safest, highest-probability word. Ideal for factual Q&A.
- **`0.5` (Balanced):** Allows mild phrasing variety while staying accurate.
- **`0.8 – 1.0` (Creative / Random):** Gives lower-probability words a real chance. Great for stories or brainstorming, less reliable for facts.

### 5. Streamlit & `st.form` (Why the Form Matters)
**Streamlit** turns a normal Python script into an interactive web app by re-running the script from top to bottom whenever you click a button or change a widget.
- Wrapping the text box and button inside `with st.form("qa_form"):` prevents the app from sending a request to the LLM on initial page load or while you're still adjusting sidebar sliders—it only calls the model when you explicitly click **Generate**.

### 6. Environment Variables & Secrets (`.env` / `st.secrets`)
API keys are like house keys—you should never hardcode them into Python files or push them to GitHub.
- Locally, `python-dotenv` (`load_dotenv()`) reads them from a private `.env` file that `.gitignore` keeps off GitHub.
- On Streamlit Community Cloud, `st.secrets` reads them securely from your app's **Secrets** dashboard.

---

## Run Locally with Ollama

### Prerequisites
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running

Pull at least one model:
```bash
ollama pull llama3.2:1b
```

### Setup & Launch
```bash
git clone https://github.com/Yuvansh-thx/langchain-ollama-qa-app.git
cd langchain-ollama-qa-app

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Deploy on Streamlit Community Cloud

Because `http://localhost:11434` only exists on your personal computer, Streamlit Cloud's servers cannot reach your local Ollama directly. You have two ways to run this in the cloud:

### Option A: Use a Cloud API (Easiest & Free Tier Friendly with Groq/Gemini)
1. Push this repo to GitHub (already done).
2. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with GitHub.
3. Click **Create app** -> **Yup, I have an app** (or **Deploy a public app from GitHub**).
4. Select:
   - **Repository:** `Yuvansh-thx/langchain-ollama-qa-app`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Open **Advanced settings** -> **Secrets** and paste configuration (for example, using Groq's free API):
   ```toml
   LLM_PROVIDER = "Cloud API (OpenAI-Compatible)"
   OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
   CLOUD_MODEL = "llama-3.3-70b-versatile"
   OPENAI_API_KEY = "your-api-key-here"
   ```
   *(Or leave Secrets blank and let users enter their own API key in the sidebar.)*
6. Click **Deploy!**

### Option B: Connect Your Hosted/Tunneled Ollama Server
If you host Ollama on a remote server or expose it via a secure tunnel (e.g., Cloudflare Tunnel or ngrok), set these in Streamlit **Secrets**:
```toml
LLM_PROVIDER = "Ollama (Local / Remote)"
OLLAMA_BASE_URL = "https://your-public-ollama-url"
OLLAMA_MODEL = "llama3.2:1b"
```

---

## Project Structure

```text
.
├── app.py                   # Streamlit UI + LangChain ChatOllama / ChatOpenAI logic
├── requirements.txt         # Python dependencies
├── .env.example             # Sample environment variables
├── .gitignore               # Excludes .venv, .env, and Python cache files
├── LICENSE                  # MIT License
├── README.md                # Documentation
└── notebooks/
    └── LLM Intro.ipynb      # Introductory LangChain notebook
```
