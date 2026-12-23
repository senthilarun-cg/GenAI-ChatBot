import streamlit as st

from config import client, MODEL_NAME


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="GenAI Chat Application",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 GenAI Chat Application")
st.caption(f"Model: {MODEL_NAME}")


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

MAX_INPUT_TOKENS = 300
MAX_OUTPUT_TOKENS = 100
MAX_HISTORY_MESSAGES = 6

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are a helpful AI assistant. "
        "Provide clear and concise answers."
    )
}


# ==========================================
# INITIALIZE SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "token_usage" not in st.session_state:
    st.session_state.token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "api_requests": 0,
        "usage_reports": 0
    }


# ==========================================
# TOKEN ESTIMATION
# ==========================================

def estimate_tokens(text: str) -> int:
    """
    Estimate token usage without an additional API call.

    This is a heuristic, not an exact tokenizer.
    """

    return max(
        1,
        (len(text.encode("utf-8")) + 2) // 3
    )


# ==========================================
# CHAT HISTORY MANAGEMENT
# ==========================================

def get_llm_messages():
    """
    Build an optimized message list.

    Rules:
    1. Always include the system prompt.
    2. Always include the current user message.
    3. Include at most 6 previous messages.
    4. Stay within the estimated input budget.
    """

    messages = st.session_state.messages

    if not messages:
        return [SYSTEM_PROMPT]

    current_message = messages[-1]

    history = messages[:-1]

    history = history[-MAX_HISTORY_MESSAGES:]

    selected_messages = [
        SYSTEM_PROMPT,
        current_message
    ]

    total_tokens = sum(
        estimate_tokens(message["content"]) + 8
        for message in selected_messages
    )

    if total_tokens > MAX_INPUT_TOKENS:
        raise ValueError(
            "Your message exceeds the estimated "
            "input token limit of 1000 tokens."
        )

    # Add previous messages from newest to oldest
    for message in reversed(history):

        message_tokens = (
            estimate_tokens(message["content"]) + 8
        )

        if total_tokens + message_tokens > MAX_INPUT_TOKENS:
            break

        selected_messages.insert(1, message)

        total_tokens += message_tokens

    return selected_messages


# ==========================================
# CLEAR CHAT
# ==========================================

def clear_chat():

    st.session_state.messages = []

    st.session_state.token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "api_requests": 0,
        "usage_reports": 0
    }


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙️ Configuration")

    st.write(f"**Model:** {MODEL_NAME}")

    st.write(
        f"**Input Token Budget:** {MAX_INPUT_TOKENS}"
    )

    st.write(
        f"**Max Output Tokens:** {MAX_OUTPUT_TOKENS}"
    )

    st.write(
        f"**History Messages:** {MAX_HISTORY_MESSAGES}"
    )

    st.divider()

    st.header("📊 Token Usage")

    usage = st.session_state.token_usage

    st.metric(
        "Input Tokens",
        usage["input_tokens"]
    )

    st.metric(
        "Output Tokens",
        usage["output_tokens"]
    )

    st.metric(
        "Total Tokens",
        usage["total_tokens"]
    )

    st.metric(
        "Successful API Requests",
        usage["api_requests"]
    )

    if usage["usage_reports"] == 0:
        st.caption(
            "Token usage has not yet been reported "
            "by the API."
        )

    st.divider()

    st.button(
        "🗑️ Clear Chat",
        on_click=clear_chat,
        use_container_width=True
    )


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# USER INPUT
# ==========================================

if prompt := st.chat_input(
    "Ask your question..."
):

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # ======================================
    # LLM RESPONSE
    # ======================================

    with st.chat_message("assistant"):

        try:

            # Prepare optimized history
            llm_messages = get_llm_messages()

            # Request streaming response
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=llm_messages,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
                stream=True,
                stream_options={
                    "include_usage": True
                }
            )

            # ==================================
            # STREAM GENERATOR
            # ==================================

            def generate_response():

                usage_recorded = False

                for chunk in response:

                    # Capture token usage
                    if (
                        chunk.usage is not None
                        and not usage_recorded
                    ):

                        st.session_state.token_usage[
                            "input_tokens"
                        ] += (
                            chunk.usage.prompt_tokens or 0
                        )

                        st.session_state.token_usage[
                            "output_tokens"
                        ] += (
                            chunk.usage.completion_tokens or 0
                        )

                        st.session_state.token_usage[
                            "total_tokens"
                        ] += (
                            chunk.usage.total_tokens or 0
                        )

                        st.session_state.token_usage[
                            "usage_reports"
                        ] += 1

                        usage_recorded = True

                    # Stream text chunks
                    if chunk.choices:

                        content = (
                            chunk.choices[0].delta.content
                        )

                        if content:
                            yield content

            # Display streaming response
            assistant_response = st.write_stream(
                generate_response()
            )

            # Save completed response
            st.session_state.messages.append({
                "role": "assistant",
                "content": assistant_response
            })

            # Count successful requests
            st.session_state.token_usage[
                "api_requests"
            ] += 1

            # Refresh sidebar metrics
            st.rerun()

        except ValueError as error:

            st.warning(str(error))

        except Exception as error:

            st.error(
                f"LLM request failed: {error}"
            )