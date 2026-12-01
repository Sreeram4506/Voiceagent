# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Two audiences, served equally:
- **Solo business owners/operators** (e.g. a real-estate developer like Indraam) running their own outbound AI voice-call campaigns and checking the results themselves.
- **Agencies / teams** operating campaigns on behalf of many client businesses, who need clear multi-tenant separation and shareable client-facing reports.

They work in a task-focused, often high-volume setting: configure an AI agent, load leads, launch a campaign, then monitor calls and outcomes through the day.

## Product Purpose

SUMA AI is a voice-agent platform that places human-sounding outbound AI phone calls, in Indian languages, to a business's leads — qualifying them, following up, and booking site visits / appointments — and gives operators a dashboard to build AI "employees" (agents), run campaigns, and review every call's outcome and recording. Success is a call that feels like a real person from the business and an operator who can see, at a glance, what happened and what it cost.

## Positioning

AI voice agents that sound like a real local person, not a call centre: natural Indian-language code-mix (Tenglish / Hinglish / Kanglish), the agent follows the caller's own language mid-call, and low call latency good enough for live client demos. Multi-tenant, with login-free shareable client report links. The differentiator is human-grade, multilingual voice — the dashboard should feel as crafted and trustworthy as the calls sound.

## Operating Context

- Operators configure **AI employees / agents** (language, voice, gender, persona, speaking style, script) and tune voice.
- They upload **lead lists**, launch **campaigns** (or single calls), and watch calls move through dialing → connected → completed.
- They review **call history**, listen to **recordings**, track **cost**, and share **client report links** (HMAC-token, login-free).
- Telephony via Plivo / Exotel; voice via OpenAI Realtime (default) or Gemini Live; languages te / hi / kn / ta / en.
- Runs in production on Render; the main UI is a single-page app (`app/suma.html`) plus a login page and several legacy standalone pages.

## Capabilities and Constraints

- Screens: agents/AI employees, campaigns, leads, single call, call history + recordings, voice tuning, login.
- Multi-tenant with per-tenant data isolation and seeded default tenant.
- Lead lists contain **real customer PII** that must never be exposed or fabricated.
- Languages: Telugu, Hindi, Kannada, Tamil, Indian English.
- **UI chrome stays in English**; only the agents speak Indian languages.
- **Every current screen and feature must be preserved** — this is a visual redesign, not a feature change.
- Stack is existing: FastAPI backend serving static HTML + vanilla JS (no frontend framework); Inter + Material Symbols today.

## Brand Commitments

- The **SUMA AI** name and identity are preserved; the redesign restyles around them.
- English UI labels.
- Beyond those, the user granted full freedom to restructure and restyle boldly ("nothing else is sacred").

## Evidence on Hand

- Real call recordings and real tenant/campaign data (e.g. Indraam Developers; Vijayawada campaigns).
- Real cost figures per call (OpenAI Realtime + telephony).
- No testimonials, benchmarks, customer logos, or pricing claims are established — future work must not fabricate them.

## Product Principles

1. **Sound human, look crafted.** The product's value is calls that feel personal; the interface must feel equally considered and trustworthy, never generic SaaS.
2. **Operators live here daily.** Scanability, speed, and consistent patterns outrank decoration; brand lives in precise details.
3. **Multi-tenant clarity.** A solo owner and an agency team must always know exactly whose data they are looking at.
4. **Outcomes and cost up front.** Call results, status, and spend are the numbers operators came for — surface them plainly.
5. **Indian-market, multilingual reality.** Language, names, and currency (₹/lakhs) are first-class, not afterthoughts.

## Accessibility & Inclusion

Data-dense operator UI: needs strong contrast, clear focus states, and keyboard-navigable controls. No formal standard was specified; design to sensible WCAG-AA contrast as a floor.
