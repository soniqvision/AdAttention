"""
Qualitative analysis module using Claude API.
Sends the original image and heatmap to get insights about the ad.
"""

import base64
import json
import os

import anthropic
import cv2
import numpy as np


async def analyze_ad(
    original_image: np.ndarray,
    heatmap_overlay: np.ndarray,
) -> dict:
    """
    Analisa o anúncio usando Claude Vision API.

    Args:
        original_image: Imagem original BGR
        heatmap_overlay: Imagem com overlay de heatmap BGR

    Returns:
        Dict com análise estruturada
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {
            "available": False,
            "message": "ANTHROPIC_API_KEY not configured. Set the environment variable to enable qualitative analysis.",
        }

    # Codificar imagens para base64
    original_b64 = _encode_image_b64(original_image)
    heatmap_b64 = _encode_image_b64(heatmap_overlay)

    client = anthropic.AsyncAnthropic(api_key=api_key)

    prompt = """You are an expert in visual attention and advertising design.

Analyze the two images below:
1. The FIRST image is the original ad.
2. The SECOND image is the same ad with a visual attention heatmap overlay (blue = low attention, red = high attention).

Provide your analysis in the following JSON format (no markdown, just raw JSON):
{
    "resumo": "Overall summary of the ad's visual effectiveness in 2-3 sentences",
    "pontos_fortes": ["list of positive aspects of the ad in terms of visual attention"],
    "pontos_fracos": ["list of identified issues"],
    "areas_quentes": "Description of the areas that attract the most attention and why",
    "areas_frias": "Description of ignored areas and their impact",
    "cta_analise": "Analysis of the Call-to-Action positioning and visibility (button, link, action text)",
    "sugestoes": ["list of concrete suggestions to improve the ad"],
    "score_estimado": 75
}

The score_estimado field should be a number from 0 to 100 representing the overall quality of the ad in terms of visual attention.

IMPORTANT: Respond ONLY with the JSON, no additional text, no markdown code blocks."""

    try:
        response = await client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": original_b64,
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": heatmap_b64,
                            },
                        },
                    ],
                }
            ],
        )

        # Extrair texto da resposta
        result_text = response.content[0].text.strip()

        # Limpar possível markdown wrapper
        if result_text.startswith("```"):
            lines = result_text.split("\n")
            result_text = "\n".join(lines[1:-1])

        analysis = json.loads(result_text)
        analysis["available"] = True
        return analysis

    except json.JSONDecodeError:
        return {
            "available": True,
            "resumo": result_text,
            "pontos_fortes": [],
            "pontos_fracos": [],
            "sugestoes": [],
            "score_estimado": None,
            "raw_response": True,
        }
    except Exception as e:
        return {
            "available": False,
            "message": f"Erro na análise: {str(e)}",
        }


def _encode_image_b64(image: np.ndarray) -> str:
    """Codifica imagem BGR para base64 PNG."""
    success, buffer = cv2.imencode('.png', image)
    if not success:
        raise RuntimeError("Falha ao codificar imagem")
    return base64.b64encode(buffer.tobytes()).decode('utf-8')
