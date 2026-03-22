try:
    from google import genai
    print("google-genai import ok")
    # Small test if possible without key just to check for binary crash
    print("Successfully reached end of test")
except Exception as e:
    print(f"Error: {e}")
