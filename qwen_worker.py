"""Persistent isolated CustomVoice process. stdout is a JSON-lines protocol."""

import argparse
import base64
import contextlib
import json
import os
from pathlib import Path
import sys
import threading
import queue
import time


def _stream_audio(model, params, send=None):
    """Give Qwen the entire text once and release PCM as it becomes available."""
    from audio_pcm import Stereo48kStream
    from qwen_stream import stream_custom_voice

    audio = Stereo48kStream()
    steps = 0
    for mono, rate, timing in stream_custom_voice(model, **params):
        steps = timing["total_steps_so_far"]
        pcm = audio.push(mono, rate)
        if pcm and send is not None:
            send({"partial": True, "pcm": base64.b64encode(pcm).decode("ascii")})
    # Faster 0.5.4 sets is_final only on a short last chunk. An exact
    # multiple of chunk_size ends by exhausting the generator instead.
    return audio.finish(), steps >= params["max_new_tokens"]


def warmup_model(model, speaker, instructions, convert, *, stream=False):
    """Exercise generation and audio decoding; never publish warmup audio."""
    params = dict(text="Привет!", language="Russian", speaker=speaker,
        instruct=instructions, temperature=0.8, top_p=0.9, max_new_tokens=64)
    if stream:
        _stream_audio(model, params)
    else:
        wavs, rate = model.generate_custom_voice(**params)
        convert(wavs[0], rate)


def _synthesize(model, request, args, can_stream, send):
    from audio_pcm import stereo48k
    from voice_style import delivery_instruction

    style = request.get("style", "normal")
    language = request.get("language", "Russian")
    if language not in ("Russian", "Japanese"):
        raise ValueError("Unsupported speech language")
    short = args.runtime == "faster" and len(request["text"]) <= 16 and style != "singing"
    params = dict(text=request["text"], language=language,
        speaker=request["speaker"], instruct=delivery_instruction(style, language),
        temperature=0.8, top_p=0.9, max_new_tokens=args.max_tokens)
    if style == "listening":
        # A listening cue must fit a brief pause. Never retry an
        # overlong take with the token budget of a full answer.
        limit = min(24, args.max_tokens)
        wavs, rate = model.generate_custom_voice(**{**params, "max_new_tokens": limit})
        if len(wavs[0]) / rate >= (limit - 1) / 12.5:
            return b"", len(wavs[0]) / rate >= limit / 12.5
    elif short:
        # 12.5 codec frames/sec. Retry a runaway take, never play a cut fragment.
        limit = min(64, args.max_tokens)
        wavs, rate = model.generate_custom_voice(
            **{**params, "max_new_tokens": limit, "do_sample": False})
        if len(wavs[0]) / rate >= (limit - 1) / 12.5:
            wavs, rate = model.generate_custom_voice(**params)
    elif can_stream and request.get("stream"):
        return _stream_audio(model, params, send)
    else:
        wavs, rate = model.generate_custom_voice(**params)
    return stereo48k(wavs[0], rate), len(wavs[0]) / rate >= args.max_tokens / 12.5


def respond(model, request, args, can_stream, send):
    """Send zero or more partial messages and exactly one terminal message."""
    try:
        pcm, limit = _synthesize(model, request, args, can_stream, send)
        terminal = {"pcm": base64.b64encode(pcm).decode("ascii")}
        if limit:
            terminal["limit"] = True
    except InterruptedError:
        terminal = {"cancelled": True}
    except Exception as exc:
        terminal = {"error": str(exc)}
    send(terminal)


def watch_parent(pid):
    # A watchdog may forcibly kill bot.py; do not leave an orphan model on GPU.
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            os._exit(0)
        kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        kernel.CloseHandle(handle)
        os._exit(0)
    else:
        import time
        while os.getppid() == pid:
            time.sleep(2)
        os._exit(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--speaker", default="Ono_Anna")
    parser.add_argument("--runtime", choices=("standard", "faster"), default="standard")
    args = parser.parse_args()
    threading.Thread(target=watch_parent, args=(args.parent_pid,), daemon=True).start()
    cache = Path(args.cache)
    for key, suffix in [("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"), ("NUMBA_CACHE_DIR", "numba")]:
        os.environ[key] = str(cache / suffix)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    transport = sys.stdout

    def send(data):
        transport.write(json.dumps(data, ensure_ascii=False) + "\n")
        transport.flush()

    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from qwen_tts import Qwen3TTSModel
        from audio_pcm import stereo48k
        from voice_style import STYLE_INSTRUCTIONS
        torch.set_num_threads(4)
        if args.runtime == "faster":
            from faster_qwen3_tts import FasterQwen3TTS
            model = FasterQwen3TTS.from_pretrained(args.model, device="cuda:0",
                dtype=torch.bfloat16, attn_implementation="sdpa",
                max_seq_len=max(2048, args.max_tokens + 512))
        else:
            model = Qwen3TTSModel.from_pretrained(args.model, device_map="cuda:0",
                dtype=torch.bfloat16, attn_implementation="sdpa")
        can_stream = args.runtime == "faster" and callable(
            getattr(model, "generate_custom_voice_streaming", None))
        started = time.monotonic()
        with torch.inference_mode():
            warmup_model(model, args.speaker, STYLE_INSTRUCTIONS["normal"], stereo48k,
                         stream=can_stream)
        torch.cuda.synchronize()
        print(f"[warmup] Пробный синтез завершён за {time.monotonic() - started:.1f}s; "
              f"{args.runtime}, cuda, bfloat16, sdpa; аудио не воспроизводится.", flush=True)
        requests = queue.Queue()
        cancelled = set()
        current = [0]

        def read_requests():
            for line in sys.stdin:
                message = json.loads(line)
                if "cancel" in message:
                    if message["cancel"] >= current[0]:
                        cancelled.add(message["cancel"])
                else:
                    requests.put(message)
            requests.put(None)

        # Faster 0.5.4 calls this once per codec step, outside CUDA capture.
        can_cancel = args.runtime == "faster" and hasattr(getattr(model, "predictor_graph", None), "run")
        if can_cancel:
            predict = model.predictor_graph.run

            def checked_predict(*args, **kwargs):
                if current[0] in cancelled:
                    raise InterruptedError("cancelled")
                return predict(*args, **kwargs)

            model.predictor_graph.run = checked_predict
        threading.Thread(target=read_requests, daemon=True).start()
        send({"ready": True, "cancel": can_cancel, "stream": can_stream})
        while (request := requests.get()) is not None:
            current[0] = request.get("id", 0)
            cancelled.difference_update([i for i in cancelled if i < current[0]])
            with torch.inference_mode():
                respond(model, request, args, can_stream, send)


if __name__ == "__main__":
    main()
