import logging
import sys

# Configure basic logging for immediate output
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# --- Mocking minimal imports from your project structure ---
try:
    # We must import from the src package since all modules are now inside it
    from src.config import get_settings
    from src.openai_client import _call_chat, GenericAppError
except ImportError as e:
    logger.error("Failed to import core modules. Ensure 'src/' folder exists and contains "
                 "config.py and openai_client.py, and that all required libraries "
                 "(like 'openai') are installed.")
    logger.error("ImportError details: %s", e)
    sys.exit(1)
# ----------------------------------------------------------

def run_llm_test():
    """
    Attempts a simple chat completion to test the API key and connectivity.
    """
    logger.info("--- Starting LLM Connectivity Test ---")
    
    settings = get_settings()
    
    # 1. Check API Key presence
    if not settings.OPENAI_API_KEY:
        logger.error("TEST FAILED: OPENAI_API_KEY is missing in your .env file or environment.")
        logger.error("Please ensure you have set OPENAI_API_KEY in .env.")
        return

    logger.info("API Key found. Attempting connection to %s...", settings.OPENAI_BASE_URL)

    test_messages = [
        {"role": "user", "content": "Respond with only the word 'OK' if you can see this message."},
    ]
    
    # Use a small, fast model for the test
    model_to_use = "gpt-3.5-turbo"
    
    try:
        # Use the internal function you use for all your LLM calls
        response_text = _call_chat(
            messages=test_messages,
            model=model_to_use,
            temperature=0.0,
            max_tokens=10
        )
        
        # 3. Check Response
        if response_text and response_text.strip().upper() == "OK":
            logger.info("TEST SUCCESS: LLM connection successful!")
            logger.info("Model '%s' responded: %s", model_to_use, response_text)
        else:
            # If the model gives anything but 'OK', it suggests connection worked but prompt failed.
            logger.warning("TEST WARNING: Connection worked, but model response was unexpected.")
            logger.warning("Expected 'OK', got: %s", response_text)

    except GenericAppError as e:
        logger.error("TEST FAILED: GenericAppError occurred.")
        logger.error("This usually indicates an API key issue, rate limiting, or network problem.")
        logger.error("Error details: %s", e)
    except Exception as e:
        logger.exception("TEST FAILED: An unexpected Python exception occurred during the API call.")
        logger.error("Error details: %s", e)


if __name__ == "__main__":
    run_llm_test()