#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF tokenizer sidecar for gemma4-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Move 37 R6: Exact full-prompt + <turn|>\n<|turn> turn-boundary LRU tokenizer cache (100% bit-exact!).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TOK_CHANNEL_OPEN = 100
TOK_CHANNEL_CLOSE = 101
MAX_CACHE = 16
MAX_CACHE_CHARS = 131072        # Skip caching giant >128K-char prompts to avoid Python RSS bloat
MAX_CACHE_TOTAL_TOKENS = 262144 # Cap total cached token IDs across each LRU cache


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache = OrderedDict()
    pref_cache = OrderedDict()
    cache_tok_counts = {id(full_cache): 0, id(pref_cache): 0}

    def put_lru(cache, key, val):
        if len(key) > MAX_CACHE_CHARS or len(val) > MAX_CACHE_TOTAL_TOKENS // 2:
            return
        cid = id(cache)
        old = cache.get(key)
        if old is not None:
            cache_tok_counts[cid] -= len(old)
        cache[key] = val
        cache.move_to_end(key)
        cache_tok_counts[cid] += len(val)
        while len(cache) > MAX_CACHE or (len(cache) > 1 and cache_tok_counts[cid] > MAX_CACHE_TOTAL_TOKENS):
            _, evicted = cache.popitem(last=False)
            cache_tok_counts[cid] -= len(evicted)

    def encode_cached(text):
        if len(text) > MAX_CACHE_CHARS:
            return tok.encode(text, add_special_tokens=False)
        hit = full_cache.get(text)
        if hit is not None:
            full_cache.move_to_end(text)
            return hit
        best_p = None
        best_ids = None
        for p_str, p_ids in pref_cache.items():
            if text.startswith(p_str) and (best_p is None or len(p_str) > len(best_p)):
                best_p = p_str
                best_ids = p_ids
        if best_p is not None:
            pref_cache.move_to_end(best_p)
            tail = text[len(best_p):]
            ids = best_ids + (tok.encode(tail, add_special_tokens=False) if tail else [])
        else:
            ids = tok.encode(text, add_special_tokens=False)
        put_lru(full_cache, text, ids)
        if len(ids) >= 256:
            cached_turn = False
            for sep, keep in [("<turn|>\n<|turn>", "<turn|>\n"), ("<end_of_turn>\n<start_of_turn>", "<end_of_turn>\n")]:
                sp = text.rfind(sep)
                if sp > 0:
                    p_str = text[:sp + len(keep)]
                    if p_str not in pref_cache:
                        p_ids = tok.encode(p_str, add_special_tokens=False)
                        if len(p_ids) <= len(ids) and ids[:len(p_ids)] == p_ids:
                            put_lru(pref_cache, p_str, p_ids)
                            cached_turn = True
                    else:
                        cached_turn = True
                    break
            if not cached_turn and len(text) > 1024:
                sp = text.rfind("\n", 0, len(text) - 160)
                if sp > 512:
                    p_str = text[:sp + 1]
                    if p_str not in pref_cache:
                        p_ids = tok.encode(p_str, add_special_tokens=False)
                        tail_ids = tok.encode(text[sp + 1:], add_special_tokens=False)
                        if p_ids + tail_ids == ids:
                            put_lru(pref_cache, p_str, p_ids)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 64 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = list(encode_cached(str(prompt)))
                if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
                    ids = [tok.bos_token_id] + ids
                in_thinking = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if content is None:
                        content = ""
                    elif isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    nm = {"role": role, "content": content}
                    if m.get("name") is not None:
                        nm["name"] = m["name"]
                    if m.get("tool_call_id") is not None:
                        nm["tool_call_id"] = m["tool_call_id"]
                    if m.get("thinking") is not None:
                        nm["thinking"] = m["thinking"]
                    elif m.get("reasoning_content") is not None:
                        nm["thinking"] = m["reasoning_content"]
                    tcs = m.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        new_tcs = []
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            ntc = dict(tc)
                            fn = ntc.get("function")
                            if isinstance(fn, dict):
                                nfn = dict(fn)
                                args = nfn.get("arguments")
                                if isinstance(args, str):
                                    s = args.strip()
                                    if not s:
                                        nfn["arguments"] = {}
                                    else:
                                        try:
                                            parsed = json.loads(s)
                                            nfn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                                        except Exception:
                                            nfn["arguments"] = {"raw": args}
                                elif args is None:
                                    nfn["arguments"] = {}
                                elif not isinstance(args, dict):
                                    nfn["arguments"] = {"value": args}
                                ntc["function"] = nfn
                            new_tcs.append(ntc)
                        nm["tool_calls"] = new_tcs
                    norm_msgs.append(nm)

                kw = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    enable_thinking = kw.pop("enable_thinking", True)
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                rendered = tok.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    **kw,
                )
                ids = encode_cached(rendered)
                tail = ids[-4:] if len(ids) >= 4 else ids
                in_thinking = (TOK_CHANNEL_OPEN in tail and TOK_CHANNEL_CLOSE not in tail)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
