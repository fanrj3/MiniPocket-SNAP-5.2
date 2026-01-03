import sys
import os
import torch
import uvicorn
import shutil
import uuid
import json
import requests
import base64
import subprocess
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, TextIteratorStreamer, AutoModelForCausalLM
from peft import PeftModel
from threading import Thread
from PIL import Image
import io
import re

# Add paths to sys.path
# sys.path.append('/data2/frj/nlp-if/minimind')
# sys.path.append('/data2/frj/nlp-if/minimind-v')
sys.path.append('/data2/frj/nlp-if/fileParser')

# Import models
import sys
import importlib.util

def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

# We need to handle the 'model' package conflict.
# Strategy: Add minimind to path, import, then remove. Then add minimind-v, import.
# But since they both use 'model' namespace, we might need to be careful.
# Actually, if we just insert at 0, import, and then insert the other at 0, the second import might use the cached 'model' package from the first one if we are not careful.
# But 'model.model_minimind' and 'model.model_vlm' are different modules.
# The problem is 'model' package itself (init).

# Let's try this:
sys.path.insert(0, '/data2/frj/nlp-if/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora
# We keep it in path for now, as the model might need it during execution? 
# No, usually only for pickling or dynamic imports.

# Now for VLM.
# If we just append, 'model' is already resolved to minimind/model.
# We need to trick python to look in minimind-v for model.model_vlm.

# Remove minimind from path temporarily to import vlm?
sys.path.remove('/data2/frj/nlp-if/minimind')
sys.path.insert(0, '/data2/frj/nlp-if/minimind-v')

# We also need to make sure 'model' package is re-evaluated or extended.
# Since 'model' is already in sys.modules, Python won't look for it again.
# We might need to manually import model.model_vlm using file path or extend the path of the 'model' package.

import model
model.__path__.append('/data2/frj/nlp-if/minimind-v/model')

from model.model_vlm import MiniMindVLM, VLMConfig

# Restore minimind to path just in case
sys.path.append('/data2/frj/nlp-if/minimind')

from file_utils import FileParser
from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any, Literal
import time
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

# Global variables for models
models = {}
DEVICE = "cuda:3"
QWEN_SYSTEM_PROMPT = "You are an AI assistant for image generation prompt processing. Output strictly in JSON format."

STYLE_ALIAS = {
    "arknight": "arknights",
    "arknights": "arknights",
    "wangzhi": "wangzhi",
    "impressionism": "impressionism",
    "general": "none",
}

def load_models():
    print("Loading models...")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained('/data2/frj/nlp-if/minimind/model', trust_remote_code=True)
    models['tokenizer'] = tokenizer
    
    # LLM Base
    print("Loading LLM Base...")
    config = MiniMindConfig(hidden_size=640, num_hidden_layers=8, use_moe=True)
    llm_base = MiniMindForCausalLM(config)
    state_dict = torch.load('/data2/frj/nlp-if/minimind/out/full_sft_640_moe.pth', map_location=DEVICE)
    llm_base.load_state_dict(state_dict, strict=True)
    llm_base.to(DEVICE).eval()
    models['llm_base'] = llm_base
    
    # LLM LoRA
    print("Loading LLM LoRA...")
    llm_lora = MiniMindForCausalLM(config)
    llm_lora.load_state_dict(state_dict, strict=True)
    apply_lora(llm_lora)
    load_lora(llm_lora, '/data2/frj/nlp-if/minimind/out/lora/lora_identity_v3_640.pth')
    llm_lora.to(DEVICE).eval()
    models['llm_lora'] = llm_lora
    
    # VLM
    print("Loading VLM...")
    vlm_config = VLMConfig(hidden_size=768, num_hidden_layers=16, use_moe=False)
    vlm_model = MiniMindVLM(vlm_config, vision_model_path="openai/clip-vit-base-patch16")
    vlm_state_dict = torch.load('/data2/frj/nlp-if/minimind-v/out/sft_vlm_768.pth', map_location=DEVICE)
    vlm_model.load_state_dict({k: v for k, v in vlm_state_dict.items() if 'mask' not in k}, strict=False)
    vlm_model.to(DEVICE).eval()
    vlm_model.vision_encoder, vlm_model.processor = MiniMindVLM.get_vision_model("openai/clip-vit-base-patch16")
    vlm_model.vision_encoder = vlm_model.vision_encoder.to(DEVICE)
    # Ensure the whole model is on device again, just in case
    vlm_model.to(DEVICE)
    models['vlm'] = vlm_model
    models['vlm_preprocess'] = vlm_model.processor

    # Qwen3 prompt classifier
    print("Loading Qwen3 prompt classifier...")
    try:
        qwen_base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B",
            torch_dtype="auto",
            device_map="auto"
        )
        qwen_model = PeftModel.from_pretrained(
            qwen_base,
            "/data2/frj/nlp-if/qwen3-0.6b/qwen_prompt_classifier_lora_v2"
        )
        qwen_model.eval()
        qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        models['qwen_model'] = qwen_model
        models['qwen_tokenizer'] = qwen_tokenizer
        print("Qwen3 prompt classifier loaded.")
    except Exception as e:
        print(f"Failed to load Qwen3 prompt classifier: {e}")
        models['qwen_model'] = None
        models['qwen_tokenizer'] = None
    
    print("All models loaded!")

@app.on_event("startup")
async def startup_event():
    load_models()

def check_intent(text):
    try:
        # Run ./intent query "text"
        result = subprocess.run(
            ["/data2/frj/nlp-if/intent", "query", text],
            capture_output=True,
            text=True,
            cwd="/data2/frj/nlp-if"
        )
        output = result.stdout.strip()
        print(f"Intent output: {output}")
        
        # Parse confidence
        # Output format: 🎨 绘画请求 (置信度: 0.9765)
        match = re.search(r"置信度:\s*([\d\.]+)", output)
        confidence = 0.0
        if match:
            confidence = float(match.group(1))
        intent_label = "draw" if "绘画请求" in output else "chat"
        return {"label": intent_label, "confidence": confidence, "raw": output}
    except Exception as e:
        print(f"Intent check failed: {e}")
        return {"label": "unknown", "confidence": 0.0, "raw": ""}


def parse_qwen_response(text):
    # Extract JSON block from Qwen output
    if "```json" in text:
        try:
            text = text.split("```json", 1)[1].split("```", 1)[0]
        except Exception:
            pass
    elif "```" in text:
        try:
            text = text.split("```", 1)[1].split("```", 1)[0]
        except Exception:
            pass

    json_match = re.search(r"\{[\s\S]*\}", text)
    if not json_match:
        return None

    try:
        return json.loads(json_match.group(0))
    except Exception as e:
        print(f"Failed to parse Qwen JSON: {e}; raw: {text}")
        return None


def run_qwen_prompt_classifier(user_text):
    if not user_text:
        return None
    qwen_model = models.get('qwen_model')
    qwen_tokenizer = models.get('qwen_tokenizer')
    if not qwen_model or not qwen_tokenizer:
        print("Qwen prompt classifier not available.")
        return None

    messages = [
        {"role": "system", "content": QWEN_SYSTEM_PROMPT},
        {"role": "user", "content": user_text}
    ]

    text = qwen_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = qwen_tokenizer([text], return_tensors="pt").to(qwen_model.device)

    try:
        generated_ids = qwen_model.generate(
            **model_inputs,
            max_new_tokens=256,
            temperature=0.1,
            top_p=0.9
        )
    except Exception as e:
        print(f"Qwen generation failed: {e}")
        return None

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    response = qwen_tokenizer.decode(output_ids, skip_special_tokens=True)

    parsed = parse_qwen_response(response)
    if not parsed:
        return None

    # Normalize fields
    return {
        "is_drawing_query": bool(parsed.get("is_drawing_query")),
        "prompt": parsed.get("prompt", "").strip(),
        "type": parsed.get("type", "").strip()
    }


def resolve_style(user_style: str, qwen_style: str):
    user_style = (user_style or "").strip()
    if user_style and user_style.lower() != "auto":
        return user_style

    normalized = (qwen_style or "").strip().lower()
    if not normalized:
        return "arknights"

    return STYLE_ALIAS.get(normalized, "none")

def generate_image(prompt, style="arknights", image_b64=None, strength=0.75):
    api_url = "http://localhost:5001/generate"
    payload = {
        "prompt": prompt,
        "style": style or "arknights"
    }
    if image_b64:
        payload["image"] = image_b64
        payload["strength"] = strength
    try:
        response = requests.post(api_url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Image generation failed: {e}")
        return None

def parse_document(file_path):
    parser = FileParser()
    try:
        file_type = file_path.split('.')[-1]
        content = parser.parse(file_type, file_path)
        return content
    except Exception as e:
        print(f"File parsing failed: {e}")
        return f"[Error parsing file: {e}]"

@app.post("/chat")
async def chat(
    text: str = Form(""),
    use_lora: bool = Form(False),
    mode: str = Form("chat"),
    image: UploadFile = File(None),
    document: UploadFile = File(None),
    history: str = Form("[]"),
    style: str = Form("auto"),
    strength: float = Form(0.75)
):
    history_list = json.loads(history)
    trimmed_text = (text or "").strip()
    has_image = image is not None

    image_bytes = None
    image_b64 = None
    if image:
        image_bytes = await image.read()
        if image_bytes:
            image_b64 = base64.b64encode(image_bytes).decode()

    intent_label = "unknown"
    intent_conf = 0.0
    qwen_result = None
    if trimmed_text:
        intent_info = check_intent(trimmed_text)
        intent_label = intent_info.get("label", "unknown")
        intent_conf = intent_info.get("confidence", 0.0)

        need_qwen = True
        if mode != "image" and intent_label == "chat" and intent_conf >= 0.8:
            need_qwen = False

        if need_qwen:
            qwen_result = run_qwen_prompt_classifier(trimmed_text)
            print(f"--- Qwen3 Analysis ---\nInput: {trimmed_text}\nResult: {qwen_result}")

    is_draw_request = False
    if qwen_result:
        if qwen_result.get("is_drawing_query"):
            is_draw_request = True
    elif intent_label == "draw":
        is_draw_request = True

    process_type = "text_chat"
    if has_image and not trimmed_text:
        process_type = "image_to_image"
    elif is_draw_request:
        process_type = "text_image_to_image" if has_image else "text_to_image"
    elif mode == "image" and trimmed_text:
        # User forces image mode; still try to translate via Qwen if not already done
        if not qwen_result:
            qwen_result = run_qwen_prompt_classifier(trimmed_text)
        process_type = "text_to_image"
    elif has_image:
        process_type = "vlm"

    doc_content = ""
    if document and process_type in ("text_chat", "vlm"):
        temp_filename = f"temp_{uuid.uuid4()}.{document.filename.split('.')[-1]}"
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(document.file, buffer)
        doc_content = parse_document(temp_filename)
        os.remove(temp_filename)

        if doc_content:
            text = f"{text}\n\n[Attachment Content]:\n{doc_content}"
            trimmed_text = text.strip()

    user_style = (style or "auto").strip() or "auto"

    if process_type in ("text_to_image", "text_image_to_image", "image_to_image"):
        if process_type != "text_to_image" and not image_b64:
            return JSONResponse(content={"type": "error", "message": "Image input missing for image-to-image."}, status_code=400)

        prompt_for_image = ""
        if qwen_result and qwen_result.get("prompt"):
            prompt_for_image = qwen_result.get("prompt")
        elif trimmed_text:
            prompt_for_image = trimmed_text
        else:
            prompt_for_image = "High quality, keep the main content, enhance details."

        final_style = resolve_style(user_style, qwen_result.get("type") if qwen_result else None)

        result = generate_image(
            prompt_for_image,
            style=final_style,
            image_b64=image_b64 if process_type != "text_to_image" else None,
            strength=strength
        )

        if result and "image" in result:
            meta = result.get("meta", {"mode": process_type, "style": final_style})
            meta.update({"mode": process_type, "style": final_style})
            return JSONResponse(content={"type": "image", "data": result["image"], "meta": meta})
        return JSONResponse(content={"type": "error", "message": "Image generation failed."}, status_code=500)

    tokenizer = models['tokenizer']
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    messages = history_list + [{"role": "user", "content": text}]

    if process_type == "vlm":
        if not image_bytes:
            return JSONResponse(content={"type": "error", "message": "Image content missing for VLM."}, status_code=400)

        model = models['vlm']
        preprocess = models['vlm_preprocess']

        pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        pixel_values = MiniMindVLM.image2tensor(pil_image, preprocess).to(DEVICE).unsqueeze(0)

        messages[-1]['content'] = f"{models['vlm'].params.image_special_token}\n{messages[-1]['content']}"

        inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(inputs_text, return_tensors="pt", truncation=True).to(DEVICE)

        generation_kwargs = dict(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=512,
            do_sample=True,
            top_p=0.85,
            temperature=0.65,
            streamer=streamer,
            pixel_values=pixel_values,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    else:
        model = models['llm_lora'] if use_lora else models['llm_base']

        inputs = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(DEVICE)

        generation_kwargs = dict(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=2048,
            do_sample=True,
            top_p=0.85,
            temperature=0.85,
            streamer=streamer,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    def stream_generator():
        for new_text in streamer:
            yield new_text

    return StreamingResponse(stream_generator(), media_type="text/plain")

# --- OpenAI API Compatible Endpoints ---

class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]

class ChatCompletionRequest(BaseModel):
    model: str = "minimind"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    max_tokens: Optional[int] = 2048
    stop: Optional[Union[str, List[str]]] = None
    style: Optional[str] = "auto"

class ImageGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = "unstable-snap"
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    response_format: Optional[str] = "b64_json" # Default to b64_json for easier handling
    style: Optional[str] = "auto"
    image: Optional[str] = None
    strength: Optional[float] = 0.75

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "minipocket-snap-5.2", "object": "model", "created": int(time.time()), "owned_by": "minipocket"},
            {"id": "minipocket-snap-5.2-lora", "object": "model", "created": int(time.time()), "owned_by": "minipocket"},
            {"id": "minipocket-snap-5.2-v", "object": "model", "created": int(time.time()), "owned_by": "minipocket"},
            {"id": "unstable-snap", "object": "model", "created": int(time.time()), "owned_by": "system"}
        ]
    }

@app.post("/v1/responses")
async def responses_api_placeholder():
    raise HTTPException(
        status_code=400, 
        detail="MiniPocket does not support the experimental 'Responses API'. Please disable 'Use Responses API Specification' in LobeChat settings."
    )

from fastapi import Request

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, raw_request: Request):
    # 1. Parse Messages and Check for Images
    processed_messages = []
    image_input = None
    last_user_content = ""
    
    for msg in request.messages:
        content = msg.content
        role = msg.role
        
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if part.get("type") == "text":
                    text_parts.append(part["text"])
                elif part.get("type") == "image_url":
                    # Handle Image
                    image_url = part["image_url"]["url"]
                    if image_url.startswith("data:image"):
                        # Extract base64
                        base64_str = image_url.split(",")[1]
                        image_data = base64.b64decode(base64_str)
                        image_input = Image.open(io.BytesIO(image_data)).convert('RGB')
                    # We only support one image for now for VLM
            
            full_text = "\n".join(text_parts)
            processed_messages.append({"role": role, "content": full_text})
            if role == "user":
                last_user_content = full_text
        else:
            processed_messages.append({"role": role, "content": content})
            if role == "user":
                last_user_content = content

    # 2. Select Model
    use_lora = "lora" in request.model
    has_image = image_input is not None
    user_style = (request.style or "auto").strip() or "auto"

    intent_label = "unknown"
    intent_conf = 0.0
    qwen_result = None
    trimmed_text = last_user_content.strip() if last_user_content else ""

    if trimmed_text:
        intent_info = check_intent(trimmed_text)
        intent_label = intent_info.get("label", "unknown")
        intent_conf = intent_info.get("confidence", 0.0)

        need_qwen = True
        if "unstable-snap" not in request.model and intent_label == "chat" and intent_conf >= 0.8:
            need_qwen = False

        if need_qwen:
            qwen_result = run_qwen_prompt_classifier(trimmed_text)

    is_draw_request = False
    if qwen_result and qwen_result.get("is_drawing_query"):
        is_draw_request = True
    elif intent_label == "draw":
        is_draw_request = True

    process_type = "text_chat"
    if has_image and not trimmed_text:
        process_type = "image_to_image"
    elif is_draw_request:
        process_type = "text_image_to_image" if has_image else "text_to_image"
    elif "unstable-snap" in request.model and trimmed_text:
        # Force draw mode for unstable-snap model and translate if possible
        if not qwen_result:
            qwen_result = run_qwen_prompt_classifier(trimmed_text)
        process_type = "text_image_to_image" if has_image else "text_to_image"
    elif has_image:
        process_type = "vlm"

    if process_type in ("text_to_image", "text_image_to_image", "image_to_image"):
        image_b64 = None
        if has_image:
            buffer = io.BytesIO()
            image_input.save(buffer, format="PNG")
            image_b64 = base64.b64encode(buffer.getvalue()).decode()

        if process_type != "text_to_image" and not image_b64:
            raise HTTPException(status_code=400, detail="Image input missing for image generation")

        prompt_for_image = ""
        if qwen_result and qwen_result.get("prompt"):
            prompt_for_image = qwen_result.get("prompt")
        elif trimmed_text:
            prompt_for_image = trimmed_text
        else:
            prompt_for_image = "High quality, keep the main content, enhance details."

        final_style = resolve_style(user_style, qwen_result.get("type") if qwen_result else None)
        result = generate_image(
            prompt_for_image,
            style=final_style,
            image_b64=image_b64 if process_type != "text_to_image" else None,
            strength=0.75
        )

        if not result or "image" not in result:
            raise HTTPException(status_code=500, detail="Image generation failed")

        img_data = base64.b64decode(result["image"])
        filename = f"gen_{uuid.uuid4()}.png"
        filepath = os.path.join("static", "generated", filename)
        with open(filepath, "wb") as f:
            f.write(img_data)

        base_url = str(raw_request.base_url).rstrip("/")
        img_url = f"{base_url}/static/generated/{filename}"

        created_time = int(time.time())
        id_str = f"chatcmpl-{uuid.uuid4()}"
        content_str = f"![Generated Image]({img_url})"

        return {
            "id": id_str,
            "object": "chat.completion",
            "created": created_time,
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content_str
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }

    tokenizer = models['tokenizer']
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    # 3. Generate
    if process_type == "vlm":
        model = models['vlm']
        preprocess = models['vlm_preprocess']
        
        if processed_messages:
            processed_messages[-1]['content'] = f"{models['vlm'].params.image_special_token}\n{processed_messages[-1]['content']}"
        
        pixel_values = MiniMindVLM.image2tensor(image_input, preprocess).to(DEVICE).unsqueeze(0)
        
        inputs_text = tokenizer.apply_chat_template(processed_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(inputs_text, return_tensors="pt", truncation=True).to(DEVICE)
        
        generation_kwargs = dict(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=request.max_tokens or 512,
            do_sample=True,
            top_p=request.top_p,
            temperature=request.temperature,
            streamer=streamer,
            pixel_values=pixel_values,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    else:
        model = models['llm_lora'] if use_lora else models['llm_base']
        
        inputs = tokenizer.apply_chat_template(processed_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(DEVICE)
        
        generation_kwargs = dict(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=request.max_tokens or 2048,
            do_sample=True,
            top_p=request.top_p,
            temperature=request.temperature,
            streamer=streamer,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # 4. Response Handling
    created_time = int(time.time())
    id_str = f"chatcmpl-{uuid.uuid4()}"
    
    if request.stream:
        def openai_stream_generator():
            for new_text in streamer:
                chunk = {
                    "id": id_str,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": request.model,
                    "choices": [{"index": 0, "delta": {"content": new_text}, "finish_reason": None}]
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            
            # End chunk
            end_chunk = {
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": request.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
            yield f"data: {json.dumps(end_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(openai_stream_generator(), media_type="text/event-stream")
    else:
        full_response = ""
        for new_text in streamer:
            full_response += new_text
            
        return {
            "id": id_str,
            "object": "chat.completion",
            "created": created_time,
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": full_response
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": -1, # Not calculated
                "completion_tokens": -1,
                "total_tokens": -1
            }
        }

@app.post("/v1/images/generations")
async def images_generations(request: ImageGenerationRequest):
    # Use existing generate_image function
    # It returns {"image": base64_string, "meta": ...}
    user_style = (request.style or "auto").strip() or "auto"
    qwen_result = run_qwen_prompt_classifier(request.prompt)

    prompt_for_image = request.prompt
    if qwen_result and qwen_result.get("prompt"):
        prompt_for_image = qwen_result.get("prompt")

    final_style = resolve_style(user_style, qwen_result.get("type") if qwen_result else None)

    result = generate_image(
        prompt_for_image,
        style=final_style,
        image_b64=request.image,
        strength=request.strength or 0.75
    )
    
    if not result or "image" not in result:
        raise HTTPException(status_code=500, detail="Image generation failed")
        
    return {
        "created": int(time.time()),
        "data": [
            {
                "b64_json": result["image"],
                "revised_prompt": prompt_for_image
            }
        ]
    }

@app.post("/v1/files")
async def upload_file(file: UploadFile = File(...), purpose: str = Form("assistants")):
    # This endpoint parses the file and returns the content.
    # Standard OpenAI /v1/files returns file metadata, not content.
    # But for this "Service", we want to use it for "Document Upload" capability.
    # I will return the standard metadata BUT add a custom "content" field or "parsed_text" field.
    
    temp_filename = f"temp_{uuid.uuid4()}.{file.filename.split('.')[-1]}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    doc_content = parse_document(temp_filename)
    os.remove(temp_filename)
    
    file_id = f"file-{uuid.uuid4()}"
    
    return {
        "id": file_id,
        "object": "file",
        "bytes": 0, # We didn't measure
        "created_at": int(time.time()),
        "filename": file.filename,
        "purpose": purpose,
        "status": "processed",
        "parsed_content": doc_content # Custom field for immediate usage
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
