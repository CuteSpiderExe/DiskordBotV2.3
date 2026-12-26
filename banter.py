"""Short-lived group context for optional, low-priority voice comments."""

import asyncio
from collections import deque
import re
import time

import config
import request_control


class Banter:
    HISTORY_SEC = 45
    MAX_WAIT_SEC = 5

    def __init__(self, speaker, generate, quiet_token, *, next_at=0.):
        self.speaker = speaker
        self.channel = speaker.vc.channel
        self.generate = generate
        self.quiet_token = quiet_token
        self._turns = deque(maxlen=6)
        self._expiry = None
        self._task = None
        self._voice = None
        self.next_at = next_at
        self._last_line = ""

    def _expire(self):
        if self._expiry:
            self._expiry.cancel()
            self._expiry = None
        now = time.monotonic()
        while self._turns and self._turns[0][0] + self.HISTORY_SEC <= now:
            self._turns.popleft()
        if self._turns:
            delay = self._turns[0][0] + self.HISTORY_SEC - now
            self._expiry = asyncio.get_running_loop().call_later(delay, self._expire)

    def cancel(self):
        if self._task:
            self._task.cancel()
            self._task = None
        if self._voice:
            self.speaker.withdraw(self._voice)
            self._voice = None

    def clear(self):
        self.cancel()
        self._turns.clear()
        self._last_line = ""
        self._expire()

    def hear(self, uid, text, language):
        """Called only for completed, unaddressed speech from this channel."""
        self.cancel()
        now = time.monotonic()
        text = " ".join(text.split())
        if not text or len(text) > 320:
            return
        self._turns.append((now, uid, text))
        self._expire()
        words = re.findall(r"\w+", text)
        if (now < self.next_at or self.speaker.busy or not words
                or (len(words) == 1 and len(words[0]) < 5)
                or (len(self._turns) == 1 and len(words) < 7)):
            return
        pause = self.quiet_token(capturing=True)
        if pause is None:
            return
        # Only the local session sees Discord IDs. Speaker numbers start over
        # with each prompt and preserve who said what within this conversation.
        numbers = {}
        turns = [(numbers.setdefault(who, len(numbers) + 1), line)
                 for _, who, line in self._turns]
        self._task = asyncio.create_task(self._comment(turns, language, pause))

    async def _comment(self, turns, language, pause):
        request = request_control.Request()
        token = request_control.current.set(request)
        deadline = time.monotonic() + config.BANTER_PAUSE_SEC + self.MAX_WAIT_SEC

        def still_quiet():
            return time.monotonic() < deadline and self.quiet_token() == pause

        try:
            await asyncio.sleep(config.BANTER_PAUSE_SEC)
            if self.speaker.busy or not still_quiet():
                return
            line = await asyncio.wait_for(
                asyncio.to_thread(self.generate, turns, language=language),
                timeout=self.MAX_WAIT_SEC)
            if not line or line == self._last_line or not still_quiet():
                return
            self._voice = self.speaker.interject(line, still_quiet)
            if self._voice:
                self.next_at = time.monotonic() + config.BANTER_COOLDOWN_SEC
                self._last_line = line
                self._turns.clear()
                self._expire()
                print("[banter] Подготовлена короткая реплика.")
        except (asyncio.TimeoutError, request_control.RequestCancelled):
            pass
        except Exception as exc:
            print(f"[banter] Реплика пропущена ({type(exc).__name__}).")
        finally:
            request.cancel()
            request_control.current.reset(token)
            if self._task is asyncio.current_task():
                self._task = None
