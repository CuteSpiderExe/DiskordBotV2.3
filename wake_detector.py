"""Optional CPU prefilter. Keep sherpa's ONNX runtime isolated from Whisper."""
import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading


def worker():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    import sherpa_onnx
    import numpy as np
    root = Path(sys.argv[2])
    model = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(root / 'encoder.int8.onnx'), decoder=str(root / 'decoder.int8.onnx'),
        joiner=str(root / 'joiner.int8.onnx'), tokens=str(root / 'tokens.txt'), num_threads=3)
    for line in sys.stdin.buffer:
        stream = model.create_stream()
        data = np.frombuffer(base64.b64decode(line), dtype='<i2').astype(np.float32) / 32768
        stream.accept_waveform(16000, data)
        model.decode_stream(stream)
        print(json.dumps(stream.result.text), flush=True)


class WakeDetector:
    def __init__(self, libs, weights):
        self.process = subprocess.Popen(
            [sys.executable, '-u', __file__, libs, weights],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.results = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.results.put(line)
        self.results.put(None)

    def candidate(self, pcm, pattern):
        # Called under the STT lock. Ambiguous names still require Whisper.
        self.process.stdin.write(base64.b64encode(pcm) + b'\n')
        self.process.stdin.flush()
        line = self.results.get(timeout=3)
        if not line:
            raise RuntimeError('wake detector stopped')
        text = json.loads(line).lower()
        return (not text or pattern.search(text) is not None
                or bool({'ре', 'оре', 'аре', 'ари', 'арии'} & set(text.split())))

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=3)


if __name__ == '__main__':
    worker()
