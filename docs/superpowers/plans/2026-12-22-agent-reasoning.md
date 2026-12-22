# Agent Reasoning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fixed chains, scripted numbers through tools, skills by cause, and a reflection that brings missed chances back in.

**Architecture:** `method.py` holds every limit and the one rule that turns verdicts into a decision; prompts, tools, the scoreboard and the replay of old evenings all call it. `desk.py` computes all numbers of an evening before any model is asked, `toolbox.py` hands them out. `misses.py` follows what was not bought, `agents/reviewer` reflects, `learning.py` tests and records.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-reasoning-design.md`

## Global Constraints

- Test first. `team/` keeps its import ban and the 420-line limit. No real call in tests. No prices or outside texts in the repository.
- An agent can be stricter than the rule, never looser. A tool without data says `unknown` and its step is neutral.
- Everything is point in time: tools read only what the evening knew.

## Review Focus

1. A company whose cash figures do not add up: `unknown`, not a number.
2. A model that never calls a compulsory tool, or loops: one reminder, then a failed card.
3. A missed stock that doubled after falling 30%: not missed.
4. A lesson or a limit that comes from one lucky year: the replay needs the added buys to pay.
5. Old cards without steps: ignored by the reflection, still readable.

## Tasks

1. `method.py`, config `team.method`; `start.py` (four-fact score, luck, similar cases), command `team fit`.
2. Company money in `sources/sec.py`; `desk.py`; `toolbox.py` with calculator and skills; reminder for compulsory tools in `llm/tool_loop.py`.
3. The four agents: chains first in the answer format, prompts, seven skills; model comparison adjusted.
4. Pipeline, scoreboard (verdicts and steps instead of probabilities), page.
5. `misses.py`, `learning.py`, `agents/reviewer`.
6. Tests of Section 8, documents, independent review, merge, live config.
