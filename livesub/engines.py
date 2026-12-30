"""本地语音识别（mlx-audio）与翻译（mlx-lm）。"""

import os
import re
import time


class ASR:
    def __init__(self, model_id):
        t0 = time.time()
        from mlx_audio.stt.utils import load_model
        self.model = load_model(model_id)
        print(f'[asr] Qwen3-ASR 就绪 ({time.time()-t0:.1f}s)', flush=True)

        self._language = None
        self._can_resume = type(self.model).__module__.endswith('.qwen3_asr.qwen3_asr')

    def _resume(self, pcm, prefix):
        """Qwen3-ASR (mlx-audio 0.5) 用已定稿的句子做一次批量预填充。
        每拍重编音频，保留整窗上下文，只逐词解码新内容。不能跨音频窗复用 KV。
        """
        import mlx.core as mx
        from mlx_audio.lm.generate import generate_step
        m = getattr(self.model, "_model", self.model)
        features, mask, count = m._preprocess_audio(pcm)
        prompt = m._build_prompt(count, self._language)
        ids = m._tokenizer.encode(prefix, add_special_tokens=False)
        prompt = mx.concatenate([prompt, mx.array([ids], dtype=prompt.dtype)], axis=1)
        embeddings = m._build_inputs_embeds(prompt, m.get_audio_features(features, mask))
        eos = m._eos_token_ids()
        tail = []
        for token, _ in generate_step(prompt=prompt[0], input_embeddings=embeddings[0],
                                      model=m, max_tokens=512):
            if int(token) in eos:
                break
            tail.append(int(token))
        return prefix + m._tokenizer.decode(tail, skip_special_tokens=True)

    def recognize(self, pcm, prefix):
        if prefix and self._can_resume and self._language:
            try:
                return self._resume(pcm, prefix).strip()
            except Exception as exc:
                self._can_resume = False
                print(f'[asr] 转用完整识别 ({type(exc).__name__})', flush=True)
        return self(pcm)

    def __call__(self, seg_f32):
        out = self.model.generate(seg_f32)
        langs = getattr(out, 'language', None)
        self._language = langs[0] if isinstance(langs, list) and langs else None
        text = (out.text if hasattr(out, 'text') else str(out)).strip()
        # 幻觉过滤：仅"全串同一字符反复"才算（set<=2 会误伤中文短句如"好。"）
        if text and len(text) >= 3 and len(set(text)) == 1:
            return ''
        return text


class Translator:
    def __init__(self, path, target='Chinese'):
        t0 = time.time()
        from mlx_lm import load
        self.model, self.tokenizer = load(path)
        self.target = target
        print(f'[mt] 翻译模型就绪: {os.path.basename(path)} ({time.time()-t0:.1f}s)', flush=True)

    def _instruction(self):
        return '翻译成中文：' if self.target == 'Chinese' else f'Translate to {self.target}:'

    def _prompt(self, text, terms=()):
        instruction = self._instruction()
        if terms:
            instruction = ('根据以下术语表，遵循术语翻译要求，完成翻译任务：\n'
                           + '\n'.join(terms) + '\n\n' + instruction)
        msgs = [{'role': 'user', 'content': f'{instruction}\n\n{text}'}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)

    def __call__(self, text, *, on_prefix=None, prefer=None, draft=None, terms=()):
        from mlx_lm import generate, stream_generate
        prompt = self._prompt(text, terms) if terms else self._prompt(text)
        # CJK 按字符计（空白分词会把中文长句当 1-2 词 → max_tokens 截断译文）
        n_units = max(len(text.split()), len(text) // 2, 1)
        limit = min(768, 80 + int(n_units * 2.5))
        if on_prefix is not None and draft and not getattr(self, '_batch_disabled', False):
            try:
                verified = self._verified_preview(prompt, draft, prefer, limit, on_prefix)
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
                # A different MLX release or model may not support trimmed caches.
                self._batch_disabled = True
                print(f'[mt] 使用逐词解码 ({type(exc).__name__})', flush=True)
            else:
                if verified is not None:
                    return re.sub(r'<think>.*?(?:</think>|$)', '', verified, flags=re.S).strip()
        if on_prefix is None:
            resp = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=limit)
        else:
            resp = ''
            options = {}
            if prefer:
                ids = self.tokenizer.encode(prefer, add_special_tokens=False)
                if ids:
                    options['logits_processors'] = [_PrefixPreference(ids[:10])]
            for part in stream_generate(self.model, self.tokenizer, prompt=prompt,
                                        max_tokens=limit, **options):
                resp += part.text
                if part.text and not part.finish_reason and '<' not in resp:
                    on_prefix(resp.strip())
        # max_tokens 截断可能砍在 </think> 前——未闭合也要清干净
        return re.sub(r'<think>.*?(?:</think>|$)', '', resp, flags=re.S).strip()


class HyTranslator(Translator):
    def __init__(self, path, target='Chinese'):
        super().__init__(path, target)
        # Hy-MT3 leaves lazy MLX tensors tied to the loader thread's stream.
        # Materialize them here before the first request on a different thread.
        self('Hello.')

    def _instruction(self):
        if self.target == 'Chinese':
            return '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：'
        return f'Translate the following text into {self.target}. Output the translation only:'

    def _verified_preview(self, prompt, draft, prefer, limit, on_prefix):
        """Score the previous translation in parallel against the *new* source.

        Each row predicts the next token given the preceding candidates. Only
        rows through the first disagreement are valid. The cache is private to
        this call and the rejected tail is trimmed before ordinary decoding.
        """
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache
        tok = self.tokenizer
        bias = tok.encode(prefer, add_special_tokens=False)[:10] if prefer else []
        guesses = tok.encode(draft, add_special_tokens=False)[:min(32, limit - 1)]
        if len(guesses) < 4 or guesses[:len(bias)] != bias:
            return None
        cache = make_prompt_cache(self.model)
        if not can_trim_prompt_cache(cache):
            return None
        add = tok.bos_token is None or not prompt.startswith(tok.bos_token)
        ids = tok.encode(prompt, add_special_tokens=add)
        scores = self.model(mx.array([ids + guesses]), cache=cache)[0, len(ids)-1:]
        if bias:
            # Same preference as serial generation. Rows past a mismatch
            # are discarded, including any preference on those rows.
            scores = scores.at[mx.arange(len(bias)), mx.array(bias)].add(1.0)
        predictions = mx.argmax(scores, axis=-1).tolist()
        if len(predictions) != len(guesses) + 1:
            return None
        accepted, seed = _verified_tokens(guesses, predictions)
        reject = len(guesses) - len(accepted)
        if reject and trim_prompt_cache(cache, reject) != reject:
            return None
        if seed in tok.eos_token_ids:
            return tok.decode(accepted, clean_up_tokenization_spaces=False)
        accepted.append(seed)

        def render():
            value = tok.decode(accepted, clean_up_tokenization_spaces=False)
            if value and '<' not in value and '�' not in value:
                on_prefix(value.strip())
            return value

        value = render()
        if len(accepted) < limit:
            for part in stream_generate(self.model, tok, prompt=[seed], prompt_cache=cache,
                                        max_tokens=limit-len(accepted)):
                if part.token in tok.eos_token_ids:
                    break
                accepted.append(part.token)
                value = render()
        return value


def _verified_tokens(guesses, predictions):
    for i, guess in enumerate(guesses):
        if predictions[i] != guess:
            return guesses[:i], predictions[i]
    return guesses[:], predictions[-1]


class _PrefixPreference:
    """Break near ties in favor of the last preview while tokens agree.

    The match lives on the MLX stream. Reading a token back into Python here
    would serialize generation. No text is forced or spliced into a result.
    """
    def __init__(self, ids):
        self.ids = ids
        self.index = 0
        self.matches = None

    def __call__(self, tokens, logits):
        i = self.index
        if i >= len(self.ids):
            return logits
        self.index += 1
        weight = 1.0
        if i:
            match = tokens[-1] == self.ids[i - 1]
            self.matches = match if self.matches is None else self.matches & match
            weight = weight * self.matches
        return logits.at[0, self.ids[i]].add(weight)
