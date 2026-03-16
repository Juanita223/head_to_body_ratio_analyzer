import torch
import requests
from PIL import Image
import io
import base64

class HeadToBodyRatioAnalyzer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "openai_api_key": ("STRING", {
                    "default": "sk-你的API密钥在这里",
                    "placeholder": "输入OpenAI API密钥"
                }),
                "endpoint": ("STRING", {
                    "default": "https://api.vimsai.com/v1"
                }),
                "model": ([
                    "gpt-4o",
                    "gpt-4o-mini", 
                    "gpt-4.1-nano",
                    "deepseek-r1",
                    "deepseek-chat",
                    "gemini-2.0-flash-lite",
                    "qvq-max-2025-05-15"
                ], {
                    "default": "gpt-4o",
                    "tooltip": "选择使用的大语言模型"
                }),
                "max_token": ("INT", {
                    "default": 150, 
                    "min": 1, 
                    "max": 4096
                }),
                "temperature": ("FLOAT", {
                    "default": 0.122, 
                    "min": 0.0, 
                    "max": 2.0, 
                    "step": 0.01
                }),
                "seed": ("INT", {
                    "default": 42,
                    "min": 0,
                    "max": 18446744073709552,
                    "tooltip": "随机种子，范围0 - 18446744073709552"
                }),
                "prompt": ("STRING", {
                    "default": "你是一个设计师，擅长计算头身比，根据我的参考图，告诉我图片模特头身比是多少，如果大于等于1：8，输出关键词 '玉壶春瓶'，否则输出'葫芦瓶'。请只输出关键词，不要有其他内容。",
                    "multiline": True
                }),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result",)
    FUNCTION = "analyze_ratio"
    CATEGORY = "AI Analysis"

    def analyze_ratio(self, image, openai_api_key, endpoint, model, max_token, temperature, seed, prompt):
        try:
            # 图像预处理
            image_tensor = image[0]
            image_array = (image_tensor * 255).byte().numpy().astype('uint8')
            image_pil = Image.fromarray(image_array, 'RGB')
            
            # 调整图像大小
            image_pil.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            
            # 转换为base64
            buffered = io.BytesIO()
            image_pil.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            # API请求
            headers = {
                "Authorization": f"Bearer {openai_api_key}",
                "Content-Type": "application/json"
            }
            
            # 根据模型类型调整请求格式
            if "gemini" in model.lower():
                # Gemini格式
                payload = {
                    "model": model,
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {
                                    "inline_data": {
                                        "mime_type": "image/png",
                                        "data": image_base64
                                    }
                                }
                            ]
                        }
                    ],
                    "generationConfig": {
                        "maxOutputTokens": max_token,
                        "temperature": temperature
                    }
                }
            elif "qvq" in model.lower():
                # QVQ格式（假设与OpenAI兼容）
                payload = {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_base64}",
                                        "detail": "auto"
                                    }
                                }
                            ]
                        }
                    ],
                    "max_tokens": max_token,
                    "temperature": temperature,
                    "seed": seed
                }
            else:
                # OpenAI兼容格式（包括DeepSeek）
                payload = {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_base64}",
                                        "detail": "auto"
                                    }
                                }
                            ]
                        }
                    ],
                    "max_tokens": max_token,
                    "temperature": temperature,
                    "seed": seed
                }
            
            response = requests.post(f"{endpoint}/chat/completions", headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            
            # 根据不同API响应格式解析结果
            if "gemini" in model.lower():
                # Gemini响应格式
                answer = result["candidates"][0]["content"]["parts"][0]["text"].strip()
            elif "choices" in result:
                # OpenAI兼容格式
                answer = result["choices"][0]["message"]["content"].strip()
            else:
                # 其他格式，尝试通用解析
                answer = str(result).strip()
            
            # 清理响应
            cleaned_answer = answer.strip('"\' \n\r\t')
            if "玉壶春瓶" in cleaned_answer:
                return ("玉壶春瓶",)
            elif "葫芦瓶" in cleaned_answer:
                return ("葫芦瓶",)
            else:
                return (cleaned_answer,)
                
        except Exception as e:
            return (f"错误: {str(e)}",)

# 节点注册
NODE_CLASS_MAPPINGS = {
    "HeadToBodyRatioAnalyzer": HeadToBodyRatioAnalyzer
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HeadToBodyRatioAnalyzer": "头身比分析器"
}