import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("tts-server")

FLASK_URL = "http://localhost:5000/api/synthesize"
print("model ruuning")

@mcp.tool()
def synthesize(text: str, language: str = "en"):
    """
    Convert text into speech using backend TTS API
    """

    response = requests.post(
        FLASK_URL,
        data={
            "text": text,
            "language": language
        }
    )

    if response.status_code != 200:
        return {"error": "TTS generation failed"}

    with open("output.wav", "wb") as f:
        f.write(response.content)

    return {
        "audio_file": "output.wav"
    }


if __name__ == "__main__":
    mcp.run(transport="stdio") 