"""Talk to an OmniDimension agent over its web-call WebSocket with our simulated Telugu caller; record both sides.

Writes <out_dir>/<scenario>.wav (both sides, 16 kHz) and .json (transcript, reply gaps). Needs OMNIDIM_API_KEY
and OPENAI_API_KEY in .env. See call_tests/OMNIDIMENSION.md.

Usage: VA_DATABASE_URL=sqlite:///local_test.db python call_tests/omni_call.py <agent_id> <scenario> <out_dir>
"""
import asyncio, base64, json, os, sys, time
from pathlib import Path

import httpx, numpy as np, soundfile as sf, websockets
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "call_tests"))
import scenario_call as sc  # noqa: E402

RATE = 16000
CHUNK = RATE * 2 // 10  # 100 ms of PCM16
AGENT_DONE_S = 1.0
MAX_SECONDS = 240


def env(name: str) -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip()
    return os.environ[name]


async def main(agent_id: int, scenario_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario = sc.SCENARIOS[scenario_name]
    omni = {"Authorization": f"Bearer {env('OMNIDIM_API_KEY')}"}
    async with httpx.AsyncClient(timeout=60) as http:
        r = await http.post("https://omnidim.io/api/v1/sessions/create", headers=omni,
                            json={"agent_id": agent_id, "type": "voice"})
        r.raise_for_status()
        ws_url = r.json()["ws_url"]
    oa = httpx.AsyncClient(timeout=60, headers={"Authorization": f"Bearer {env('OPENAI_API_KEY')}"})
    caller = sc.Caller(scenario, oa)

    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0
    agent_segs, caller_segs, transcript, gaps = [], [], [], []
    state = {"play_until": 0.0, "last_media": 0.0, "agent_text": "", "ended": False, "speaking": False,
             "caller_stopped": None}

    async with websockets.connect(ws_url, max_size=None) as ws:
        async def receive():
            async for raw in ws:
                msg = json.loads(raw)
                ev, payload = msg.get("event"), (msg.get("media") or {}).get("payload")
                if ev == "media" and payload:
                    pcm = base64.b64decode(payload)
                    start = max(now(), state["play_until"])
                    if state["caller_stopped"] is not None:
                        gaps.append(round(start - state["caller_stopped"], 2))
                        state["caller_stopped"] = None
                    agent_segs.append((start, pcm))
                    state["play_until"] = start + len(pcm) / (RATE * 2)
                    state["last_media"] = now()
                elif ev == "clear":
                    state["play_until"] = now()
                elif ev == "last_system_message" and payload:
                    state["agent_text"] = payload
                elif ev == "end_call":
                    state["ended"] = True
            state["ended"] = True

        async def mic():  # a live microphone: silence unless the caller is speaking
            silence = bytes(CHUNK)
            while not state["ended"]:
                if not state["speaking"]:
                    await ws.send(json.dumps({"type": "audio", "data": base64.b64encode(silence).decode()}))
                await asyncio.sleep(0.1)

        async def speak(pcm: bytes):
            state["speaking"] = True
            caller_segs.append((now(), pcm))
            for i in range(0, len(pcm), CHUNK):
                await ws.send(json.dumps({"type": "audio", "data": base64.b64encode(pcm[i:i + CHUNK]).decode()}))
                await asyncio.sleep(0.1)
            state["speaking"] = False
            state["caller_stopped"] = now()

        async def converse():
            done = False
            for _turn in range(sc.MAX_TURNS):
                while not state["ended"]:  # wait until the agent has finished its turn
                    t = now()
                    if state["last_media"] and t - state["last_media"] > AGENT_DONE_S and t > state["play_until"] + 0.3:
                        break
                    if now() > MAX_SECONDS:
                        return
                    await asyncio.sleep(0.1)
                if state["ended"] or done:
                    return
                said, state["agent_text"], state["last_media"] = state["agent_text"], "", 0.0
                transcript.append(["agent", said])
                line, done = await caller.reply(said)
                if not line:
                    continue
                transcript.append(["caller", line])
                r = await oa.post(f"{sc.OPENAI}/audio/speech", json={
                    "model": sc.CALLER_VOICE_MODEL, "voice": "ash", "input": line,
                    "instructions": sc.CALLER_VOICE_STYLE, "response_format": "pcm"})
                r.raise_for_status()
                pcm24 = np.frombuffer(r.content, dtype="<i2").astype(np.float32)
                await speak(np.clip(resample_poly(pcm24, 2, 3), -32768, 32767).astype("<i2").tobytes())
            await asyncio.sleep(4)

        tasks = [asyncio.create_task(receive()), asyncio.create_task(mic())]
        await converse()
        if state["agent_text"]:
            transcript.append(["agent", state["agent_text"]])
        state["ended"] = True
        await ws.close()
        for t in tasks:
            t.cancel()
    await oa.aclose()

    end = max([s + len(p) / (RATE * 2) for s, p in agent_segs + caller_segs] or [0]) + 0.5
    mix = np.zeros(int(end * RATE) + 1, dtype=np.int32)
    for start, pcm in agent_segs + caller_segs:
        x = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.int32)
        i = int(start * RATE)
        mix[i:i + len(x)] += x[: len(mix) - i]
    sf.write(str(out_dir / f"{scenario_name}.wav"), np.clip(mix, -32768, 32767).astype(np.int16), RATE)
    report = {"scenario": scenario_name, "length_s": round(end, 1), "reply_gaps_s": gaps, "transcript": transcript}
    (out_dir / f"{scenario_name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
