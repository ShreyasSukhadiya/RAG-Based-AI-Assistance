"""
Example usage of the Google Gemini API.

This script shows how to initialize the Gemini client using the
`GEMINI_API_KEY` environment variable and send a simple prompt.
"""

from google import genai


def main():
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Explain how AI works in a few words",
    )
    print(response.text)


if __name__ == "__main__":
    main()
