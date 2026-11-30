import os

import streamlit as st
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

LOCAL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
        "suggested_models": ["meta-llama/llama-3.1-8b-instruct:free"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "suggested_models": [],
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


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    """Query the OpenAI-compatible /models endpoint for models accessible to this key."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    models = sorted(m.id for m in client.models.list().data if getattr(m, "id", None))
    return models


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

        configured_base_url = get_setting("OPENAI_BASE_URL", "")
        base_url = st.text_input(
            "API Base URL",
            value=configured_base_url or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
            help="Loaded automatically if set in .env or Streamlit Secrets.",
        )

        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live_models = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live_models:
                    available_models = live_models
            except Exception:
                pass

        configured_model = get_setting("CLOUD_MODEL", "")
        default_cloud_model = configured_model or preset["default_model"]
        if available_models:
            default_idx = (
                available_models.index(default_cloud_model)
                if default_cloud_model in available_models
                else 0
            )
            selected_cloud_model = st.selectbox(
                "Model",
                available_models,
                index=default_idx,
                key=f"cloud_select_{preset_name}",
            )
            custom_cloud_model = st.text_input(
                "Or custom model ID",
                value="",
                key=f"cloud_custom_{preset_name}",
            )
            model_name = custom_cloud_model.strip() or selected_cloud_model
        else:
            model_name = st.text_input(
                "Model Name",
                value=default_cloud_model,
                key=f"cloud_model_{preset_name}",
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
            elif "404" in str(exc) or "does not exist" in str(exc).lower():
                st.info(
                    "This model ID was not found or is not enabled for your API key. "
                    "Try selecting another model from the Model dropdown in the sidebar "
                    "(for Groq, e.g. llama-3.1-8b-instant), or check your provider's Limits/Models page."
                )
