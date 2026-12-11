# OmniDimension evaluation

OmniDimension (omnidim.io) is a hosted voice-agent platform: it brings its own phone line, speech-to-text,
language model and voice. This branch holds the tools used to judge it against our own Gemini Live calls.
The production call path is unchanged and still runs on our Gemini / OpenAI engines.

## Setup used (2026-12-11)

- API base `https://omnidim.io/api/v1`, header `Authorization: Bearer $OMNIDIM_API_KEY`.
- Test agent **292579** "Suma - Indraam test (Telugu)", created over the API with the Indraam sales brief from
  `scenario_call.py`:
  - voice: Cartesia "Sindhu - Conversational Partner" (`07bc462a-c644-49f1-baf7-82d5599131be`), Telugu, female
  - speech-to-text: Soniox, `["te", "en"]`, 300 ms silence timeout, standard noise reduction
  - model: gpt-4.1-mini (account default)
- Agent versioning is not in the free plan, so calls use the agent as saved; no publish step.
- Phone calls (`POST /calls/dispatch`) go out from OmniDimension's default number (+91 80487 99598).
- Web calls (`POST /sessions/create`, then the returned `ws_url`) take 16 kHz mono PCM16 as
  `{"type": "audio", "data": <base64>}` and send `media`, `clear`, `last_system_message` and `end_call` events.

## Test caller

`call_tests/omni_call.py` connects to an agent's web call and runs one of the `scenario_call.py` personas
against it, recording both sides:

    VA_DATABASE_URL=sqlite:///local_test.db python call_tests/omni_call.py 292579 interested_books call_tests/scenarios/omni_1

## Findings: `interested_books`, against our Gemini on the same caller

| | OmniDimension | Gemini (`feat/humanized-gemini`) |
|---|---|---|
| Delay after the caller stops | 1.1-2.8 s (about 1.8 s average, growing during the call); web call, phone adds a little | about 0.8 s |
| Reply length | often three sentences | one or two |
| Wording slips | "ఆధారపడి", "నీ free demo" (rude to a stranger) | "ధన్యవాదాలు", "ఆధారపడి" |
| "Feels a bit costly" | ignored | ignored |
| Booking | asked for a time, then did not book | booked Saturday 3 PM |
| Checking question at the end | "ఇంకేమైనా help కావాలా?" | none |

One run is a small sample; the voice itself has to be judged by ear from the recording.

## Cost

Per minute of voice AI, phone line billed separately at the carrier rate for the destination:

| Plan | Monthly | Per minute | Included |
|---|---|---|---|
| Free | $0 | $0.063 | ~20 min |
| Starter | $20 | $0.063 | ~317 min |
| Jump Starter | $60 | $0.060 | ~1,000 min |
| Growth | $200 | $0.056 | ~3,571 min |
| Enterprise | custom | down to $0.035 | custom |

Numbers from $5 a month; importing your own number is free.

## Telephony and Plivo

OmniDimension imports numbers from Twilio, Exotel and Vobiz, or through a SIP trunk (Starter plan and up).
Plivo is not supported directly. Plivo's SIP trunking (Zentrunk) might work through the SIP-trunk import, but
outbound calls with an Indian caller ID over SIP are unverified: ask Plivo before relying on it. Exotel or
Vobiz are the direct routes for Indian numbers.
