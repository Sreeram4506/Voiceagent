"""One live call bridged to Google's Gemini Live API instead of OpenAI Realtime.

Behaves like RealtimeSession (same prompt, greeting made while the phone rings, silence check-ins,
booking, goodbye before hang-up, cost log); only the wire protocol and audio rates differ.
Phone audio goes in at 8 kHz as-is; Gemini speaks at 24 kHz, which is brought down to 8 kHz.
"""

import asyncio
import base64
import json
import os
import time
from contextlib import suppress

import numpy as np
import websockets
from scipy.signal import firwin, lfilter

from app.streaming import vertex_auth
from app.streaming.echo_gate import frame_levels
from app.streaming.backchannel import ListeningCue, clips
from app.streaming.protocol import clear_message, media_message
from app.streaming.realtime_cost import GeminiUsage
from app.streaming.realtime_session import (
    _HEADERS_KW, END_OF_TURN_SILENCE_MS, GOODBYE_ASK, TOOLS, RealtimeSession, is_goodbye,
)

GEMINI_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")
GEMINI_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
# Proactive audio is served only on the v1alpha endpoint of the public API.
GEMINI_URL_EXPRESSIVE = GEMINI_URL.replace(".v1beta.", ".v1alpha.")

# How the voice should carry itself, for native-audio Gemini. Not for the professional style, which keeps
# one calm, steady voice (call 120). No filler words: they made calls sound worse (humanize.md, 2026-11-18).
_VOICE_DELIVERY = """# Talk with them, not at them
- REACT TO WHAT THEY JUST SAID FIRST, IN YOUR OWN WORDS. If they ask anything, even off topic (where you are, a film, a joke), answer it in one easy line like a person would, then come back to your topic only if it fits.
- If they say several things at once, pick up each one briefly; never skip a question or a worry they raised.
- Lines quoted in your brief show the mood, not a script: NEVER RECITE THEM WORD FOR WORD OR ONE AFTER ANOTHER. Say something in that spirit only when it fits the moment.
- Never say the same sentence twice in a call; if they ask again, say it differently or more simply.
- If what you heard makes no sense, say so casually and ask again; never answer something they did not say.
- A chatty caller is a good sign: chat back briefly and warmly. Only say goodbye when they want to end the call.
- Stay in the call's language for the whole call. Never switch because a word or accent sounded like another language; switch only if they clearly speak whole sentences in it.

# How your voice sounds
- Talk like a real person on the phone, never like someone reading: natural rises and falls, words flowing into each other the way people really speak.
- Let your pace follow the meaning: easy parts a little quicker, a tiny pause just before a day, time or price so it lands.
- Show feeling with your voice, not with extra words: brighter when they agree, softer and slower when they are worried or busy, a short natural laugh only if they joke.
- Before answering something tricky, a brief silent pause is fine; never fill it with "uh" or "umm".
- Show you listened by picking up their own words in your answer, not just a bare "okay" on its own.
- Keep the same voice, accent and age for the whole call.

# Taking turns like a person
- If they stop in the middle of a thought (an unfinished sentence, "అంటే...", "and...", a number half said), stay silent and let them finish; don't reply yet.
- While you are talking, a short "హా", "ఓకే", "సరే", "hmm" or "అవును" from them only means they are listening: carry on with what you were saying, never stop or start over. Stop only when they really start saying something.
- If their voice broke up or the line cut out, say sorry warmly and ask again, for example "సారీ అండి, line కొంచెం break అయింది, ఇంకోసారి చెప్తారా?"; never pretend you heard.
- After you ask a question, stop and wait for their answer; never answer it yourself."""
# Spoken reactions a Telugu speaker really uses on the phone, mixing Telugu and English the way people do.
# These are reactions to what was said, not "uh/umm" fillers (those still made calls worse, 2026-11-18).
_TELUGU_REACTIONS = """# Sound like a real Telugu speaker: react first, Telugu and English mixed
- This replaces the "small reaction only now and then" rule above. Start most replies with a short, natural reaction to what they just said, the way people in Hyderabad or Vijayawada really talk on the phone, then say your point. Mix Telugu and English words freely.
- Pick the reaction that fits the feeling, for example:
  - surprise or interest: "ఓహ్ అవునా?", "అవునా అండి?", "oh really, అలాగా?", "ఓ నిజమా?"
  - agreeing or following along: "ఓకే ఓకే", "హా హా, కరెక్ట్ అండి", "అవును అవును", "హా, అర్థమైంది"
  - good news or a nice detail: "ఓకే ఓకే, నైస్ అండి!", "వావ్, సూపర్ అండి", "అది చాలా బాగుంది"
  - a problem, loss or worry: "అయ్యో, అవునా?", "అది చాలా బాధగా అనిపిస్తుంది నాకు", "అయ్యో, పాపం అండి", "అర్థమైంది అండి, కష్టమే"
  - taking a moment: "హ్మ్, ఓకే...", "సరే సరే", "అలాగా..."
  - moving on with a question: "ఓకే అండి, మరి...", "సరే, అయితే చెప్పండి...", "మీరు ఏ type of service కోసం check చేస్తున్నారు?"
- Use a different reaction each time; never the same one twice in a row, and never more than one at the start of a reply.
- Keep reactions short and warm, said with real feeling in the voice; skip one when a direct answer fits better.
- Use simple spoken words (అండి, సరే, ఓకే, కరెక్ట్, actually, nice, problem లేదు), never bookish Telugu."""

_STEADY_STYLES = {"professional"}


def expressive() -> bool:
    """Ignoring noise and filler sounds (proactive audio). On by default on the public API; on Vertex only
    with GEMINI_EXPRESSIVE=1 until verified there. GEMINI_EXPRESSIVE=0 turns them off everywhere."""
    setting = os.getenv("GEMINI_EXPRESSIVE", "").strip()
    if setting in ("0", "1"):
        return setting == "1"
    return not vertex_auth.enabled()


def gemini_url() -> str:
    """The public API endpoint: v1alpha when the expressive settings are on."""
    return GEMINI_URL_EXPRESSIVE if expressive() else GEMINI_URL
# Sulafat: picked by the owner on 2026-11-26 from all 30 Gemini voices; clearly female (~229 Hz) and among the
# steadiest. Gacrux, the earlier pick, measures about 127 Hz and sounded like a man on the phone.
GEMINI_VOICES = {"female": "Sulafat", "male": "Charon"}
LANGUAGE_CODES = {"te": "te-IN", "hi": "hi-IN", "en": "en-IN", "ta": "ta-IN", "kn": "kn-IN"}


def is_location_rejection(error: Exception) -> bool:
    """Gemini's public API closes the socket this way when the server's region is not supported."""
    return "location is not supported" in str(error).lower()


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(word[:1].upper() + word[1:] for word in rest)


def camel_keys(value):
    """Vertex may reply with snake_case field names (setup_complete, server_content); the public API
    uses camelCase. Normalise to camelCase, leaving tool-call arguments exactly as the model wrote them."""
    if isinstance(value, list):
        return [camel_keys(item) for item in value]
    if isinstance(value, dict):
        return {_camel(key): (item if key == "args" else camel_keys(item)) for key, item in value.items()}
    return value


def _gemini_schema(schema: dict) -> dict:
    """Gemini's function schema spells JSON types in capitals (OBJECT, STRING)."""
    out = {**schema, "type": schema["type"].upper()}
    if "properties" in schema:
        out["properties"] = {key: _gemini_schema(value) for key, value in schema["properties"].items()}
    return out


def _function(tool: dict) -> dict:
    function = {"name": tool["name"], "description": tool["description"]}
    if tool["parameters"].get("properties"):
        function["parameters"] = _gemini_schema(tool["parameters"])
    return function


FUNCTIONS = [_function(tool) for tool in TOOLS]
# Speech must last this long before it counts as the caller starting to talk, so a quick "haan" does not.
SPEECH_START_PADDING_MS = int(os.environ.get("VA_SPEECH_START_PADDING_MS", "400"))
# Only these models accept emotion awareness (probed 2026-12-20; gemini-3.8-live and gemini-4-live refuse it).
_EMOTION_MODELS = ("native-audio",)


def supports_emotion(model: str) -> bool:
    return any(tag in model for tag in _EMOTION_MODELS)


CALLER_VOICE_LEVEL = 500.0  # frame RMS above line hiss (~50-200): the caller is talking
HANG_UP_WAIT_SECONDS = 5.0  # how long to wait for the model to finish its goodbye after end_call


class Downsampler:
    """24 kHz -> 8 kHz PCM with a filter that carries over between chunks, so chunk edges don't click."""

    def __init__(self) -> None:
        self._taps = firwin(63, 3400, fs=24000)
        self._state = np.zeros(len(self._taps) - 1)
        self._offset = 0  # samples seen so far, to keep every third sample across chunk boundaries

    def __call__(self, pcm: bytes) -> bytes:
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float64)
        filtered, self._state = lfilter(self._taps, 1.0, samples, zi=self._state)
        kept = filtered[(-self._offset) % 3::3]
        self._offset += len(samples)
        return np.clip(kept, -32768, 32767).astype("<i2").tobytes()


class GeminiLiveSession(RealtimeSession):
    def __init__(self, *args, voice_gender: str = "female", speaking_style: str = "humanized", **kwargs):
        super().__init__(*args, voice_gender=voice_gender, speaking_style=speaking_style, **kwargs)
        if speaking_style not in _STEADY_STYLES:
            self._instructions = f"{self._instructions}\n\n{_VOICE_DELIVERY}"
            if self._language == "te":
                self._instructions = f"{self._instructions}\n\n{_TELUGU_REACTIONS}"
        self._voice = GEMINI_VOICES.get(voice_gender, GEMINI_VOICES["female"])
        self.usage = GeminiUsage()
        self._downsample = Downsampler()
        self._log: list[list[str]] = []  # [role, text] in call order
        self._turn = 0
        self._turn_done = asyncio.Event()
        self._turn_text = ""  # what the agent has said in the reply now being spoken
        self._turn_cut_off = False  # the caller interrupted that reply
        # Short "హ్మ్ / హా" sounds while the caller talks for a while; not for the calm professional style.
        listening = os.getenv("VA_LISTENING_SOUNDS", "1") != "0" and speaking_style not in _STEADY_STYLES
        self._cue = ListeningCue()
        self._cue_clips = clips(voice_gender, self._language) if listening else ()

    @property
    def turns(self) -> list[tuple[str, str]]:
        turns: list[tuple[str, str]] = []
        for role, text in self._log:
            text = text.strip()
            if not text:
                continue
            if turns and turns[-1][0] == role:
                turns[-1] = (role, f"{turns[-1][1]} {text}")
            else:
                turns.append((role, text))
        return turns

    async def on_audio(self, frame: bytes) -> None:
        self.frames_received += 1
        if self.recorder:
            self.recorder.caller(frame)
        if self.ended or self._ws is None or time.monotonic() < self._guard_until:
            return
        blocked_before = self._echo_gate.blocked_frames
        heard = self._without_echo(frame)
        if self._echo_gate.blocked_frames > blocked_before:
            # Only the agent's own voice coming back. Gemini bills every second of audio it is sent and
            # re-bills it as context on each later reply, so silence here is not worth sending.
            return
        now = time.monotonic()
        loud = bool(heard) and frame_levels(heard).max() >= CALLER_VOICE_LEVEL
        if loud:
            # Gemini sends the caller's words only after they stop, so without this the "are you still
            # there?" check fires while they are mid-sentence.
            self._quiet_since = now
        if self._cue_clips:
            self._cue.hear(loud, now)
            if self._cue.due(now, agent_busy=self._responding or now < self._play_until):
                await self._listening_sound()
        audio = {"data": base64.b64encode(heard).decode(), "mimeType": "audio/pcm;rate=8000"}
        await self._send_json({"realtimeInput": {"audio": audio}})

    # ---- Gemini socket ---------------------------------------------------

    async def _run(self) -> None:
        try:
            headers = {"x-goog-api-key": self._api_key}
            url = gemini_url()
            if vertex_auth.enabled():
                # Google Cloud Vertex AI: regional endpoint, no location check, OAuth token instead of a key.
                token = await asyncio.to_thread(vertex_auth.access_token)
                headers = {"Authorization": f"Bearer {token}"}
                url = vertex_auth.url()
            proxy_url = "" if vertex_auth.enabled() else os.getenv("VA_GEMINI_PROXY", "").strip()
            if proxy_url:
                # The public Gemini API geo-blocks some server regions (e.g. Render Singapore) with a
                # 1007 "User location is not supported" close. Route the socket through a proxy in a
                # supported region (VA_GEMINI_PROXY, e.g. http://host:port or socks5://host:port).
                import ssl as _ssl
                from urllib.parse import urlsplit
                from python_socks.async_.asyncio import Proxy
                _host = "generativelanguage.googleapis.com"
                try:
                    _u = urlsplit(proxy_url)
                    _ok = bool(_u.scheme and _u.hostname and _u.port)
                except ValueError:
                    _ok = False
                if not _ok:
                    raise ValueError(
                        "VA_GEMINI_PROXY must be scheme://host:port with a numeric port, e.g. "
                        "http://1.2.3.4:3128 or socks5://user:pass@1.2.3.4:1080 (url-encode special chars)")
                _sock = await Proxy.from_url(proxy_url).connect(dest_host=_host, dest_port=443)
                _cm = websockets.connect(url, max_size=None, sock=_sock,
                                         ssl=_ssl.create_default_context(), server_hostname=_host,
                                         **{_HEADERS_KW: headers})
            else:
                _cm = websockets.connect(url, max_size=None, **{_HEADERS_KW: headers})
            async with _cm as ws:
                self._ws = ws
                backend = f"vertex/{vertex_auth.location()}" if vertex_auth.enabled() else "developer"
                print(f"[Gemini] connected at {time.monotonic() - self._t0:.2f}s"
                      f"{' via proxy' if proxy_url else ''} model={self._model} backend={backend}"
                      f" expressive={expressive()}")
                await self._send_json(self._setup_message())
                async for raw in ws:
                    await self._on_message(json.loads(raw))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[Gemini] socket error: {type(e).__name__}: {e}")
            if is_location_rejection(e):
                from app.streaming import factory
                factory.mark_gemini_location_blocked()
        finally:
            self._ws = None
            if not self._ready.is_set():
                self.failed = True
                self._ready.set()
            elif self._on_end and not self.ended and self._end_task is None:
                self._end_task = asyncio.create_task(self._finish())

    def _setup_message(self) -> dict:
        code = LANGUAGE_CODES.get(self._language)
        speech = {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self._voice}}}
        transcription = {}
        if code:
            speech["languageCode"] = code
            transcription = {"languageCodes": [code]}
        generation = {"responseModalities": ["AUDIO"], "speechConfig": speech}
        if expressive() and supports_emotion(self._model):
            # Hears the caller's mood in their voice and answers in a matching tone.
            generation["enableAffectiveDialog"] = True
        extra = {}
        if expressive():
            # Stays quiet for noise, side talk and "mm" sounds instead of replying to them. Emotion-aware
            # replies (enableAffectiveDialog) are not used: gemini-3.8-live rejects every request with 1007.
            extra["proactivity"] = {"proactiveAudio": True}
        return {"setup": {
            "model": vertex_auth.model_path(self._model) if vertex_auth.enabled() else f"models/{self._model}",
            "generationConfig": generation,
            **extra,
            "systemInstruction": {"parts": [{"text": self._instructions}]},
            "tools": [{"functionDeclarations": FUNCTIONS}],
            "realtimeInputConfig": {"automaticActivityDetection": {
                "silenceDurationMs": END_OF_TURN_SILENCE_MS, "prefixPaddingMs": SPEECH_START_PADDING_MS,
                # Low start sensitivity plus the padding: a short "haan" or "ok" while the agent talks is
                # not taken as the caller cutting in. Low end sensitivity: a thinking pause is not the end.
                "startOfSpeechSensitivity": "START_SENSITIVITY_LOW",
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW"}},
            "inputAudioTranscription": transcription,
            "outputAudioTranscription": transcription,
        }}

    async def _send_json(self, message: dict) -> None:
        ws = self._ws
        if ws is not None:
            with suppress(websockets.ConnectionClosed):
                await ws.send(json.dumps(message))

    async def _say(self, instruction: str) -> None:
        """Ask the model to speak now, e.g. the greeting or a check-in."""
        turn = {"role": "user", "parts": [{"text": f"[From the call system, not the caller] {instruction}"}]}
        await self._send_json({"clientContent": {"turns": [turn], "turnComplete": True}})

    async def _on_message(self, message: dict) -> None:
        message = camel_keys(message)
        if "setupComplete" in message and not self._ready.is_set():
            self._ready.set()
            print(f"[Gemini] session ready at {time.monotonic() - self._t0:.2f}s voice={self._voice}")
            await self._say(self._opening_instruction())
        if "usageMetadata" in message:
            self.usage.add(message["usageMetadata"])
        if "toolCall" in message:
            await self._handle_calls(message["toolCall"].get("functionCalls") or [])
        if "serverContent" in message:
            await self._on_content(message["serverContent"])

    async def _on_content(self, content: dict) -> None:
        heard = (content.get("inputTranscription") or {}).get("text")
        if heard:
            self._add_text("caller", heard)
            self._quiet_since = time.monotonic()
            self._silence_checks = 0
            self._giving_up = False
            self._spoke_since_caller = False
        said = (content.get("outputTranscription") or {}).get("text")
        if said:
            self._add_text("agent", said)
            self._turn_text += said
        if content.get("interrupted"):
            self._turn_cut_off = True
            await self._barge_in()
        for part in (content.get("modelTurn") or {}).get("parts") or []:
            data = (part.get("inlineData") or {}).get("data")
            if data:
                self._responding = True
                await self._play(f"turn-{self._turn}", self._downsample(base64.b64decode(data)))
        if content.get("turnComplete"):
            self._turn += 1
            self._responding = False
            self._turn_done.set()
            # Gemini often says its goodbye but never calls end_call, which left callers on an open line.
            # A person hangs up after their own goodbye, unless the caller cut in to say something more.
            said_goodbye = is_goodbye(self._turn_text) and not self._turn_cut_off
            self._turn_text, self._turn_cut_off = "", False
            if (said_goodbye or (self._giving_up and self._spoke_since_caller)) and self._end_task is None:
                print("[Gemini] agent said goodbye: hanging up once it has played")
                self._end_task = asyncio.create_task(self._finish())

    def _add_text(self, role: str, text: str) -> None:
        if not self._log or self._log[-1][0] != role:
            self._log.append([role, ""])
        self._log[-1][1] += text

    async def _barge_in(self) -> None:
        """Gemini stopped talking because the caller spoke: drop what the phone still has queued."""
        if self._send is None or self._play_until <= time.monotonic():
            return
        self._play_until = time.monotonic()
        if self.recorder:
            self.recorder.cut_agent(self._play_until)
        with suppress(RuntimeError, OSError):
            await self._send(clear_message(self.stream_sid))

    async def _listening_sound(self) -> None:
        """Play a short "హ్మ్" to the caller mid-turn. It does not count as the agent speaking, so the echo
        gate keeps passing the caller's voice through and the model's turn-taking is untouched."""
        pcm = self._cue.pick(self._cue_clips)
        if pcm is None or self._send is None:
            return
        if self.recorder:
            self.recorder.agent(pcm, start=time.monotonic())
        with suppress(RuntimeError, OSError):
            await self._send(media_message(self.stream_sid, pcm))

    async def _check_in(self) -> None:
        await self._say(self._next_check_in())

    async def _handle_calls(self, calls: list[dict]) -> None:
        names = [call.get("name", "") for call in calls]
        self.actions.extend(names)
        for call in calls:
            if call.get("name") == "book_appointment":
                self.record_booking(call.get("args"))
        print(f"[Gemini] tools: {names} booking={self._booking or '-'}")
        responses = [{"id": call.get("id"), "name": call.get("name"), "response": {"result": "ok"}} for call in calls]
        await self._send_json({"toolResponse": {"functionResponses": responses}})
        if "end_call" not in names or self._end_task is not None:
            return
        if self._spoke_since_caller:
            self._turn_done.clear()
            self._end_task = asyncio.create_task(self._hang_up_after_turn())
        elif not self._giving_up:
            # The model hung up without a word: have it say goodbye, then hang up once that has played.
            self._giving_up = True
            await self._say(GOODBYE_ASK)

    async def _hang_up_after_turn(self) -> None:
        """end_call can arrive mid-goodbye; let the model finish the turn before hanging up."""
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._turn_done.wait(), HANG_UP_WAIT_SECONDS)
        await self._finish()
