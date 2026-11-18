import sys
from pathlib import Path

# Ensure src/ is in the Python path when running from the project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nova.llm import LLMClient


def main() -> None:
    print("Initializing LLMClient using centralized settings...")
    
    # Using context manager to ensure clean resource release via __exit__ / close()
    with LLMClient() as client:
        print(f"  - Host: {client.host}")
        print(f"  - Model: {client.model}")
        print(f"  - Timeout: {client.timeout}s")
        print(f"  - Temperature: {client.temperature}")

        prompt = "Say 'NOVA LLM integration test successful!' and briefly confirm your model name."
        print(f"\nSending prompt: {prompt}\n")

        try:
            response = client.generate(prompt=prompt)
            print("--- LLMResponse Result ---")
            print(f"  Text           : {response.text}")
            print(f"  Model          : {response.model}")
            print(f"  Processing Time: {response.processing_time:.4f}s")
            print(f"  Input Tokens   : {response.input_tokens}")
            print(f"  Output Tokens  : {response.output_tokens}")
            print(f"  Done           : {response.done}")
            print("--------------------------\n")
            print("Live integration test passed successfully!")
        except Exception as e:
            print(f"\nLive integration failed with error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()