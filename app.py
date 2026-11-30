import os

import streamlit as st
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

LOCAL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
    },
}


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


def load_answer(
    question: str,
    provider: str,
    model_name: str,
    temperature: float,
    base_url: str,
    api_key: str = "",
) -> str:
    """Invoke the selected LangChain chat model and return the response text."""
    if provider == "Ollama (Local / Remote)":
        llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
        )
    else:
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url or None,
        )

    response = llm.invoke(question)
    return response.content


st.set_page_config(page_title="LangChain Q&A App", page_icon=":robot:")
st.header("Simple Question & Answer App")
st.caption("Built with LangChain + Streamlit — supports local Ollama and Cloud APIs.")

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)

    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "llama3.2:1b")
        default_index = (
            LOCAL_MODELS.index(default_model)
            if default_model in LOCAL_MODELS
            else 0
        )
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=default_index)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
            help="Use http://localhost:11434 locally, or a remote/tunneled URL when deployed.",
        )
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", preset["base_url"]),
        )
        model_name = st.text_input(
            "Model Name",
            value=get_setting("CLOUD_MODEL", preset["default_model"]),
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
            help="Loaded automatically if set in .env or Streamlit Secrets.",
        )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="0.0 = focused and deterministic, 1.0 = more creative and varied.",
    )

with st.form("qa_form"):
    user_input = st.text_input("You:", placeholder="Ask any question...")
    submit = st.form_submit_button("Generate")

if submit:
    if not user_input.strip():
        st.warning("Please enter a question first.")
    elif provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or configure it in Secrets.")
    elif not model_name.strip():
        st.warning("Please specify a model name in the sidebar.")
    else:
        try:
            with st.spinner(f"Generating answer with {model_name}..."):
                answer = load_answer(
                    question=user_input.strip(),
                    provider=provider,
                    model_name=model_name.strip(),
                    temperature=temperature,
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                )
            st.subheader("Answer:")
            st.write(answer)
        except Exception as exc:
            st.error(f"Request failed ({model_name}): {exc}")
            if provider == "Ollama (Local / Remote)" and "localhost" in base_url:
                st.info(
                    "Note: localhost Ollama only works on your local machine. "
                    "On Streamlit Community Cloud, switch Provider to 'Cloud API (OpenAI-Compatible)' "
                    "or point Ollama Base URL to a publicly reachable Ollama server."
                )
