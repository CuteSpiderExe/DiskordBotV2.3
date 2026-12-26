"""One serialized persistent TTS worker shared by all voice channels."""

import atexit
import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from collections import OrderedDict
import request_control

import config
from voice_style import speech_language, is_fixed_reaction


class QwenBackend:
    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._responses = None
        self._cache = OrderedDict()
        self._sequence = 0
        self._can_cancel = False
        self._can_stream = False

    @staticmethod
    def _read_output(stream, responses):
        try:
            for line in stream:
                try:
                    responses.put(json.loads(line))
                except json.JSONDecodeError:
                    responses.put({"error": "Invalid response from Qwen worker"})
        finally:
            responses.put({"error": "Qwen worker exited; see qwen_tts.log"})
            stream.close()

    def _receive(self, sequence=None, on_audio=None):
        deadline = time.monotonic() + config.QWEN_TIMEOUT_SEC
        cancelling = False
        while True:
            try:
                request_control.check()
            except request_control.RequestCancelled:
                if sequence is None or not self._can_cancel:
                    self.close()
                    raise
                if not cancelling:
                    self._process.stdin.write(json.dumps({"cancel": sequence}) + "\n")
                    self._process.stdin.flush()
                    deadline = min(deadline, time.monotonic() + 3)
                    cancelling = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError("Qwen TTS timed out; worker terminated")
            try:
                response = self._responses.get(timeout=min(.1, remaining))
            except queue.Empty:
                continue
            # The lock covers the whole utterance. Even on cancellation drain
            # all pending audio up to (and including) its terminal message.
            if response.get("partial"):
                if on_audio is None:
                    raise RuntimeError("Unexpected audio from Qwen worker")
                request = request_control.current.get()
                if not cancelling and not (request and request.cancelled.is_set()):
                    on_audio(base64.b64decode(response["pcm"], validate=True))
                continue
            request_control.check()
            break
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return
        self.close()
        if not Path(config.QWEN_PYTHON).is_file() or not Path(config.QWEN_MODEL_DIR).is_dir():
            raise RuntimeError("Qwen Python/model not found; check QWEN_PYTHON and QWEN_MODEL_DIR")
        with open(Path(config.BASE_DIR) / "qwen_tts.log", "a", encoding="utf-8") as log:
            self._process = subprocess.Popen([
                config.QWEN_PYTHON, "-u", str(Path(__file__).with_name("qwen_worker.py")),
                "--model", config.QWEN_MODEL_DIR, "--cache", config.QWEN_CACHE_DIR,
                "--parent-pid", str(os.getpid()), "--max-tokens", str(config.QWEN_MAX_TOKENS),
                "--speaker", config.QWEN_SPEAKER,
                "--runtime", config.QWEN_RUNTIME,
            ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", cwd=config.BASE_DIR,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self._responses = queue.Queue()
        threading.Thread(target=self._read_output,
            args=(self._process.stdout, self._responses), daemon=True).start()
        try:
            hello = self._receive()
            self._can_cancel = hello.get("cancel", False)
            self._can_stream = hello.get("stream", False)
            if not hello.get("ready"):
                raise RuntimeError("Qwen worker did not initialize")
        except Exception:
            self.close()
            raise

    def warmup(self):
        with self._lock:
            self._start()

    def synthesize(self, text, style="normal", *, on_audio=None):
        """Deliver early PCM to on_audio if supported. Return the remaining PCM."""
        with self._lock:
            request_control.check()
            speaker = config.QWEN_SPEAKER
            cache_key = (speaker, style, text) if is_fixed_reaction(text, style) else None
            if cache_key and cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                print("[tts cache] hit")
                return self._cache[cache_key]
            self._start()
            request_control.check()
            stream = self._can_stream and on_audio is not None and not cache_key
            self._sequence += 1
            try:
                self._process.stdin.write(json.dumps({"text": text, "style": style,
                    **({"id": self._sequence} if self._can_cancel else {}),
                    **({"stream": True} if stream else {}),
                    "speaker": speaker, "language": speech_language(text)}, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                response = self._receive(self._sequence, on_audio if stream else None)
                if response.get("limit"):
                    print(f"[tts limit] Достигнут предел Qwen, символов в тексте {len(text)}. "
                          "Возможен обрыв аудио.")
                pcm = base64.b64decode(response["pcm"], validate=True)
                if cache_key and 19200 <= len(pcm) <= 192000 * 5:
                    self._cache[cache_key] = pcm
                    if len(self._cache) > 24:
                        self._cache.popitem(last=False)
                return pcm
            except request_control.RequestCancelled:
                raise
            except Exception:
                self.close()
                raise

    def close(self):
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if process.stdin:
            process.stdin.close()


backend = QwenBackend()
atexit.register(backend.close)
